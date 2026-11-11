# Second workspace (berlin-berlin-2, "server5"): feasibility and how to use it

Explore lane, 2026-11-12, branch `explore/server5-gpus`. Exploratory: no v5 job has run on server5. `[own]` = measured by us; `UNVERIFIED` = not yet checked on server5.

## 1. Reaching server5 from this machine (berlin-capstone, "server3")
- `berlin-berlin-2` resolves (10.101.154.79) and its sshd answers on port 22 [own]. Login is refused: `Permission denied (publickey,password)`. `~/.ssh/authorized_keys` holds only the platform's key (`toolmenshare`); our `~/.ssh/id_ed25519.pub` is not in it [own].
- `/home/berlin` is an NFS mount per image (`.../user_home_dir/Toolmen/berlin/Learn4.6-omni`) [own]. Both workspaces use that image, so server5 very likely sees the same `~/.ssh` (UNVERIFIED until the first login).
- **One setup step, by Po-Lin or on his OK:** `cat ~/.ssh/id_ed25519.pub >> ~/.ssh/authorized_keys` on this machine. If the home is shared, ssh works at once in both directions; if not, run the same line in a server5 terminal once.
- **Fallback without ssh:** Po-Lin pastes `bash /home/nas/Personal/Andy/MSCV-Capstone-explore-server5/scripts/s5_probe.sh info` (later: a launcher from the merged checkout) in a server5 terminal. Every probe writes to `data_s4/explore/server5/` on the NAS, which this machine reads. A detached job is started the same way: `tmux new -d -s NAME "bash driver.sh > LOG 2>&1"`.
- Driving jobs: `ssh berlin-berlin-2 'tmux new -d -s NAME "cd REPO && bash scripts/run_x.sh >> LOG 2>&1"'`; main watches `tmux ls` over ssh and the logs on the NAS. No extra Claude session is needed: one session (or main's Bash) starts and checks.

## 2. Probe and smoke test (`scripts/s5_probe.sh`, `scripts/s5_smoke.py`)
`info` (host, GPUs with foreign load, mounts, torch sm list, a matmul per GPU, code hash), `forward N` (sbev_cfar1 fifth, clean val frames, booked on the `explore` ledger line, GPU 0.045 GPU-h per run), `loader TAG CHUNK [START]` (CPU only, nice 19, 8 workers, disjoint frame chunks so no run re-reads another's frames).
`sbev_cfar1` is used because its trained run carries the current code hash; the older `sbev_grt/cfar/c` runs were trained with an earlier `data.py`/`train.py` and `sbev.forward` refuses them (that is expected, not a server5 issue).

| Check | server3 (here) | server5 |
|---|---|---|
| Track A code digest (`sha256(json(code_hashes, sorted))[:12]`) | `c37e0a77cc5f` | UNVERIFIED |
| torch 2.9.1+cu128 arch list | sm_70 75 80 86 90 100 120; matmul ok on all 4 GPUs | UNVERIFIED |
| forward, 48 clean fifth val frames, GPU 2 (Blackwell, foreign load) | 138 s wall, 89 s forward incl. cold NAS reads; 163 GPU-s booked (0.045 GPU-h); logit sha `ee773bf80fd0950f` | UNVERIFIED |
| loader, 8 workers, cold chunk of 2,500 fifth frames | 35 frames/s (1,424 frames in 40.7 s, first batch 14 s) | UNVERIFIED |
| loader, both machines at once | UNVERIFIED | UNVERIFIED |

Comparing logits across GPU models (A6000 vs Blackwell) is not bitwise: `python scripts/s5_smoke.py compare A.npz B.npz` prints the flip rate of occupied cells; the same-GPU-class pair is the strict check.

## 3. Conflicts on the shared NAS and the fixes (none touches a file in `sbev.common.code_hashes()`)
| Conflict | Fix | In the Track A hash? |
|---|---|---|
| `scripts/gpu_pick.sh`: `gpu_picks` has no host; GPU 2 picked on server5 would hide GPU 2 on server3 for 15 min; `flock` on NFS covers one client reliably, not two | One picks file and lock per machine: the original host (`GPU_PICKS_LEGACY_HOST`, default `berlin-capstone`) keeps `gpu_picks` so chains already running keep sharing it; any other host uses `gpu_picks.<hostname>`. GPU indices are per machine, so per-host files are correct and need no cross-machine lock. | no |
| `sbev/budget.py`: jsonl append from two hosts; `O_APPEND` is not atomic across NFS clients (a client appends at its cached end of file) | `budget.book()`: exclusive `flock` (a byte-range lock on NFSv4, honoured across clients and refreshing the file end), one `os.write`, `fsync`; each row also records `host`. Readers ignore the extra key; `OWN_LINES` unchanged. Test: 6 processes x 40 bookings keep 240 parseable lines. | no |
| git `index.lock` | Each worktree has its own index, so one worktree per session already avoids it. Shared files (`packed-refs`, `config`, object store) are touched only by commit/fetch/gc: run git only from sessions on this machine; server5 jobs run read-only git (`rev-parse`, in `cfar_to_bev.py`, `grt_tokens.py`), which is safe over NFS. | n/a |
| `scripts/job_queue.py` | A second runner on the same queue root would delete the first one's `*.running` marks as "left over from a crash". Keep one runner per queue root; server5 uses its own root (`--root data_s4/queue_s5`) or tmux chains. | n/a |
| `V5_ROOT`, caches, logits | Written by atomic `os.replace` and per-run names; two machines never write the same run. Rule: one run name, one machine. | n/a |

## 4. OpenPCDet rule (14) on server5
The rule is about the architecture, not the index. A pcdet driver already picks a GPU by compute capability (`PCDET_CC`, `scripts/run_det_v1_vxn.sh`). On server5: a pcdet job runs only on a GPU that `nvidia-smi --query-gpu=compute_cap` reports as 8.6, and fails on any "Error!" line, exactly as here. If server5 has no 8.6 GPU, no VoxelNeXt/pcdet job goes there. GRT, Simple-BEV, CFAR and RA code (torch 2.9.1, sm_120 in the arch list) run on Blackwell today (GPUs 2-3 here).

## 5. Work split (proposal; the VoxelNeXt gap and Phase 0 stay as they are)
Every fusion column needs Eng's `sbev/model_v5.py`, the v5 store and the VoxelNeXt target gap (Phase 0, GPUs 0-1 here, sm_86) before it starts. After that the seven Phase 1 runs are independent of each other:

| Machine | Jobs | GPU-h |
|---|---|---|
| server3 GPU 3 (Blackwell) | C+R-GRT, C+R-GRT-5, seed 1 of C+R-GRT (need Phase 0's GRT 20 Hz maps, written on this machine) + the GRT radar-clean forwards | 39 + 0.75 |
| server5 (a Blackwell GPU; an A6000 trains 2.2 x slower) | C (camera only), C+R-CFAR, C+R-CFAR-1, seed 1 of C+R-CFAR (CFAR caches exist in `scoreboard_v4/cache`, no GRT dependency) + the CFAR radar-clean forwards | 52 + 1.0 |
| server3 GPUs 0-1 | Phase 0 (VoxelNeXt gap, GRT maps, weather cache rebuild 2.7), then radar-only heads (10) | as planned |

Wall clock (13 GPU-h = about 12.5 h at 0.55 steps/s): all seven runs on GPU 3 alone are about 91 h, 3.8 days. Split as above, server3 GPU 3 needs about 1.7 days and server5 about 2.3 days if its GPU is as fast as GPU 3, so a 11/16 start ends about 11/19 instead of 11/20. With only A6000-class GPUs on server5 (2.2 x slower) it should take C and C+R-CFAR only (26 GPU-h, about 5 days): review before dispatch. The recipe gate needs C, C+R-GRT and C+R-CFAR validation forwards, so those three start first, one per GPU.

## 6. Ledger and rules
Bookings from server5 go to the same lines (`v5` for v5 work), with `host` recorded. Final folds are never read; no Tartan/AOP; OpenPCDet by compute capability; CPU jobs `nice -n 19`, at most 8 threads and 8 GB; anything over about 1 GPU-h waits for Po-Lin.
