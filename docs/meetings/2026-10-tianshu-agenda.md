# Tianshu meeting — agenda (draft, 2026-09-30; date TBD)

Mirror of the Notion page "Tianshu meeting (date TBD)" under Meeting Notes (Fall). Attendees: Tianshu Huang, Po-Lin.
Context: email thread 9/28–9/30 ("Question about GRT / red-rover from Matt's capstone group"). Only items that involve Tianshu are listed here.

## What I want to walk out with
1. A yes / no on a small Tartan* subset (2–5 h, night included) and the current GRT checkpoint.
2. A yes / no on joining 1–2 collection sessions of the current campaign in October / November, and on using that data for my course project.
3. A clear picture of the paper(s) and what kind of remote contribution would count.

## 60-second intro (what I tell him)
- Capstone: camera + radar + LiDAR fusion for BEV occupancy, robust to camera / LiDAR degradation. Final 12/7, results locked about 11/23.
- Status: GRT `base` / `occ2d` reproduced exactly on all 3 outdoor test traces; all of I/Q-1M on disk; camera baseline and a late-fusion head running; LiDAR sector occlusion + first-order rain / snow models are synthetic.
- Decided: I/Q-1M stays the main benchmark this semester. Tartan* would be the real-world part (night) instead of a new red-rover capture.
- Availability, said up front: I am out of Pittsburgh December–February and remote after that, so I cannot do the winter rain / snow sessions I offered by email. I can help on site in October / November and remotely afterwards.

## Questions

### A. Tartan* data + checkpoint (decides the real-world demo, gate 10/19)
| # | Question | Why it matters |
|---|---|---|
| A1 | Can I get 2–5 h of traces, night included? How is it transferred (rclone, disk, lab server)? | About 190 GB per hour with all modalities; we have 33 TB free and 4× A6000 |
| A2 | Can I use the current GRT checkpoint (demo only, no reported numbers without checking with you)? | The I/Q-1M tokenizer cannot load AOP data (4×3 vs 2×8) |
| A3 | Checkpoint config: tokenizer patch, chirp config, range / Doppler resolution, output grid | Needed to map its output to our BEV grid |
| A4 | The LiDAR "holes": fixed direction or random? Is there a validity mask? | Holes in the GT distort Chamfer |
| A5 | How do I find frames where the collector occludes the sensors? | Same; also matters for the camera baseline |
| A6 | Which traces did the checkpoint train on? Is there a held-out split? | Our fusion head only trains on traces GRT has not seen |
| A7 | Collection platform and speed range; hours and locations of the night traces | GRT does worse at low speed |

### B. Joining the current campaign
| # | Question | Why it matters |
|---|---|---|
| B1 | Could I join 1–2 sessions in October / November (shadow first)? | Learn the rig and the data format before working remotely |
| B2 | What training is needed before handling the rig? How are sessions scheduled? | I have 3–6 h per week |
| B3 | Could the traces I collect be used for my 15-663 (Computational Photography) final project? It requires self-collected data; topic is classical radar 3D imaging. | Decides which rig the course project uses |
| B4 | Any restriction on showing unreleased Tartan* data in public deliverables (capstone poster, video, website; course report)? | The capstone website is public |

### C. Papers and contribution
| # | Question | Why it matters |
|---|---|---|
| C1 | Is the paper a dataset paper, GRTv2 (algorithm), or both? Target venue and rough timeline? | Decides where a benchmark fits |
| C2 | What kind of contribution would be part of the paper? | I want to aim at something real, not guess |
| C3 | Would these be useful, done remotely: (a) robustness benchmark — the same synthetic degradation + sensor-failure protocol on GRT v1 and v2; (b) sim-vs-real check of the synthetic rain / snow models once the winter data exists; (c) camera / LiDAR / fusion baselines on Tartan*; (d) tooling / data processing | These are what I already have on I/Q-1M |
| C4 | Who else is working on inclement weather, so I don't duplicate? | He said several people are interested |
| C5 | When is the 100 h campaign expected to finish? | Decides when rain / snow starts |

### D. red-rover (backup)
| # | Question | Why it matters |
|---|---|---|
| D1 | What is the "minor maintenance"? Rough time to get it capturing again? | Only needed if B3 is a no |
| D2 | DCA1000 bring-up quirks (not answered by email) | Same |
| D3 | What exactly is the I/Q-1M timing issue? Fixed camera latency, drift, or dropped frames? | We self-calibrate camera–LiDAR extrinsics on I/Q-1M |

### E. Rules / permissions
| # | Question | Ask |
|---|---|---|
| E1 | From the lab's side, any issue with a course project using the lab's rig and data? Does Matt need to approve it? | Tianshu |
| E2 | Does data collected with a lab rig inside another project count as "self-collected"? Can capstone and CP share captures if each submits a different part? | Yannis, office hours 10/7 |
| E3 | OK to use Tartan* data in the capstone? OK to join collection sessions given the "hardware is a stretch goal" decision? Any issue with the sponsor agreement? | Matt, 10/12 |

## What each answer decides
| Answer | Next step |
|---|---|
| A1 + A2 yes | Time-boxed spike (loader + one inference + one figure) before 10/19 |
| A1 or A2 no | No Tartan* demo this semester; poster leads with Tables 1–3, 5 |
| B1 + B3 yes, and E2 yes | Course project uses Tartan* captures; red-rover not needed |
| B3 or E2 no | Borrow red-rover for the course project (D1, D2) |
| C3 welcomed | Port the benchmark to Tartan* after 12/7 |

## Notes
-

## Decisions
-

## Action items
- [ ] Reply to Tianshu: storage / compute answer + propose meeting times
- [ ] Ask Yannis E2 at office hours (10/7)
- [ ] Raise E3 with Matt (10/12)
