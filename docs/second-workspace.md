# Second workspace (berlin-berlin-2, "server5"): feasibility and how to use it

Explore lane, 2026-11-12, branch `explore/server5-gpus`. Exploratory: no v5 job has run on server5. `[own]` = measured by us.

## 0. Verdict
**Reachable and usable, but not for fusion training.** server5 has 4 x NVIDIA TITAN RTX (Turing, sm_75, 24 GB), all idle on 11/12 [own]. The Track A recipe there:
- trains at about **0.055 steps/s** (about 18 s per step after start-up, from 3 smoke steps) versus 0.55 on GPU 3 here: a 25,000-step column would take about **125 h** instead of 12.5 h;
- has no native bf16 (`torch.cuda.is_bf16_supported(including_emulation=False)` is False), which is the main reason for the slowdown;
- runs out of memory in a forward at batch 16 (the batch of `sbev.forward`); batch 8 fits;
- stopped after 3 training steps with `CUDA error: OS call failed or operation not supported on this OS` in the DataLoader's `pin_memory` thread (`train.py` uses `pin_memory=True`; `train.py` is hashed and is not edited).

So Phase 1's fusion runs stay on GPU 3 (and GPU 2 when its foreign load allows) here. server5 is worth using for **CPU work** (64 idle cores, 310 GB RAM, while this machine ran at load 67 on 64 cores) and for **Explore-lane GPU work** that is not a formal number, so Explore stops competing for GPUs here.

## 1. Reaching server5 from this machine (berlin-capstone, "server3")
- `berlin-berlin-2` resolves (10.101.154.79); sshd on port 22. Login was refused until our key was authorised: on 11/12, with Po-Lin's OK, `~/.ssh/id_ed25519.pub` was appended to `~/.ssh/authorized_keys` (backup of the one-line original in the session scratchpad). `/home/berlin` is the same NFS home on both machines (the appended line shows up on server5) [own], so this was the only setup step.
- Driving jobs: `ssh berlin-berlin-2 'tmux new -d -s NAME "cd REPO && bash scripts/run_x.sh > LOG 2>&1; echo EXIT \$? >> LOG"'`; logs go to the NAS and are read here. `tmux ls` on server5 goes through ssh. No extra Claude session is needed.
- Use `tmux new -d` and read the log; a foreground `ssh ... | tee` did not return within 110 s (the first torch import from the NAS is slow on a cold client).
- Fallback without ssh: Po-Lin pastes the same `tmux new -d ...` line into a server5 terminal.

## 2. Probe and smoke test (`scripts/s5_probe.sh`, `scripts/s5_smoke.py`)
`info` (host, GPUs with foreign load, mounts, torch sm list, a matmul per GPU, code hash), `forward N` (sbev_cfar1 fifth, clean validation frames, `S5_BATCH`, `S5_GPU`), `train STEPS` (smoke steps of sbev_cfar1 fifth into `data_s4/explore/server5/train_smoke_<host>`), `loader TAG CHUNK [START]` (CPU only, nice 19, 8 workers, disjoint chunks of 2,500 shuffled fifth training + validation frames, so no run re-reads another run's frames). GPU runs are booked on the `explore` ledger line.
`sbev_cfar1` is used because its trained run carries the current code hash; the older `sbev_grt`/`cfar`/`c` runs were trained with an earlier `data.py`/`train.py`, and `sbev.forward` refuses them (expected, not a server5 issue).

| Check | server3 (here) | server5 |
|---|---|---|
| GPUs | 2 x A6000 (sm_86) + 2 x RTX PRO 6000 Blackwell (sm_120); none idle on 11/12 (v5 Phase 0 on 0-1, foreign load on 2-3) | 4 x TITAN RTX 24 GB (sm_75), all idle |
| NAS | `/home/nas` nfs4 4.1, `local_lock=none` | same export, same options |
| Track A code digest (`sha256(json(code_hashes, sorted))[:12]`) | `c37e0a77cc5f` | `c37e0a77cc5f` |
| torch 2.9.1+cu128 (arch list sm_70 to sm_120) | matmul ok on all 4 | matmul ok on all 4 |
| forward, 48 clean fifth val frames | GPU 2, batch 16: 138 s wall incl. cold reads | batch 16: out of memory (needs 5.25 GiB more, 19.7 GiB in use); batch 8: 14 s wall (warm) |
| logits server3 vs server5 | | 398 of 7.8 M cells flip at logit 0 (5e-5); mean abs logit difference 0.034, max 0.375 |
| training smoke, Track A recipe, micro-batch 8 | 0.55 steps/s on GPU 3 (spec section 12) | about 0.055 steps/s; failed at step 4 in `pin_memory` |
| loader alone, 8 workers, cold | 35 frames/s at 05:20 (load low), 23 at 07:41 (load 67) | 11 and 16.4 frames/s |
| loader, both at once (07:40) | 15.5 frames/s | 15.9 frames/s (sum 31) |

Reading: the NAS gives about 30 to 35 cold frames/s in total to 8 + 8 workers; a second machine reading at the same time takes about a third off this machine's rate. A Phase 1 training run here reads 40 frames per step at 0.55 steps/s (22 frames/s, mostly from this machine's page cache), so cold, heavy NAS reading on server5 during Phase 1 can slow GPU 3: give server5 CPU jobs that read little (scoring, bootstraps, decoding) or run its heavy readers when no training starts.
Logits are not bitwise across GPU types (bf16 native on Blackwell, emulated on Turing; batch 8 vs 16): every formal column should train and forward on one GPU type.

## 3. Conflicts on the shared NAS and the fixes (none touches a file in `sbev.common.code_hashes()`)
| Conflict | Fix | In the Track A hash? |
|---|---|---|
| `scripts/gpu_pick.sh`: `gpu_picks` has no host; a pick of GPU 2 on server5 would hide GPU 2 on server3 for 15 min | One picks file and lock per machine: the original host (`GPU_PICKS_LEGACY_HOST`, default `berlin-capstone`) keeps `gpu_picks`, so chains already running keep sharing it; any other host uses `gpu_picks.<hostname>` (seen working: `gpu_picks.berlin-berlin-2`). GPU indices are per machine, so per-host files are correct and need no cross-machine lock. | no |
| `sbev/budget.py`: jsonl append from two hosts; `O_APPEND` is not atomic across NFS clients (a client appends at its cached end of file) | `budget.book()`: exclusive `flock` (with `local_lock=none` on both mounts, a byte-range lock held on the NFS server and honoured across clients; taking it refreshes the file end), one `os.write`, `fsync`; each row records `host`. Readers ignore the extra key; `OWN_LINES` unchanged. Test: 6 processes x 40 bookings keep 240 parseable lines. A server5 row is already in `explore.jsonl`. | no |
| git `index.lock` | Each worktree has its own index, so one worktree per session already avoids it. Shared files (`packed-refs`, `config`, object store) are touched by commit / fetch / gc only: run git only from sessions on this machine; server5 jobs run read-only git (`rev-parse` in `cfar_to_bev.py`, `grt_tokens.py`), which is safe over NFS. | n/a |
| `scripts/job_queue.py` | A second runner on the same queue root would delete the first one's `*.running` marks as "left over from a crash". One runner per queue root; server5 uses its own root or tmux chains. | n/a |
| File names reused across machines | Seen on 11/12: a log renamed here and re-created at once under the old name from server5 was written into the renamed file (the server5 client still had the old name cached). Give every run its own log name; never rename a file the other machine is about to open. | n/a |
| `V5_ROOT`, caches, logits | Written by atomic `os.replace` with per-run names. Rule: one run name, one machine. | n/a |

## 4. OpenPCDet rule (14) on server5
The rule is about the architecture, not the index. A pcdet driver picks a GPU by compute capability (`PCDET_CC`, `scripts/run_det_v1_vxn.sh`) and fails on any "Error!" line. server5 has no compute-8.6 GPU (all sm_75), so **no OpenPCDet / VoxelNeXt job runs on server5**; they stay on GPUs 0-1 here.

## 5. Work split (proposal)
| Machine | Jobs |
|---|---|
| server3 GPU 3 (+ GPU 2 at >= 0.55 steps/s) | all Phase 1 fusion runs as in spec section 12 (91 h on one GPU; with GPU 2 usable, about two days less) |
| server3 GPUs 0-1 | Phase 0 (VoxelNeXt gap, GRT 20 Hz maps, weather cache GRT forwards), then the radar-only heads |
| server5 CPUs | the CPU parts of Phase 0 (CFAR, RA and degradation for the rain / snow / mud cache rebuild), `motion-v5`, scoring (`eval/det_score.py`, bootstraps), Explore CPU jobs; nice 19, <= 8 threads and <= 8 GB each, several at once since its 64 cores are idle |
| server5 GPUs | Explore-lane and smoke GPU work only (batch <= 8, nothing formal), so Explore leaves this machine's GPUs to v5 |

Not proposed: fusion training on server5 (125 h per column and a `pin_memory` failure), and mixing GPU types inside one column's forwards. Phase 1's dates do not change by using server5; what it buys is CPU headroom here and fewer Explore jobs on this machine's GPUs.

## 6. Ledger and rules
Bookings from server5 go to the same lines (`v5` for v5 work, `explore` for probes) with `host` recorded. This probe booked 556 GPU-s (0.15 GPU-h) on `explore`. Final folds are never read; no Tartan/AOP; OpenPCDet only on compute-8.6 GPUs; CPU jobs `nice -n 19`, at most 8 threads and 8 GB; anything over about 1 GPU-h waits for Po-Lin.
