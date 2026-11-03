# Tianshu meeting — notes and decisions (2026-10-01)

Mirror of the Notes / Decisions / Action items of the Notion page [Tianshu meeting (10/1)](https://app.notion.com/p/3ea503add8a681088ee5ff0d3555764c). Attendees: Tianshu Huang, Po-Lin. Agenda and question numbers (A1–E3): `2026-10-tianshu-agenda.md`.

## Notes
- Met at CIC on 10/1 and saw the red-rover rig in person.
- **A1 Tartan\* subset:** yes in principle, but transfer is the bottleneck. Our server is in Taiwan, and the data is about 190 GB per hour with all modalities.
- **A2 Current GRT checkpoint (AOP):** usable, but Tianshu calls it "junky". Demo only, no reported numbers.
- **A3 Checkpoint config** (tokenizer patch, chirp, resolution, output grid): Tianshu not sure.
- **A4 LiDAR holes:** will be fixed within a few weeks.
- **A7 Platform:** handheld.
- **B1 Joining collection sessions:** yes.
- **D1 red-rover:** looks fine; Tianshu can drop by and fix it quickly.
- **D3 I/Q-1M timing issue:** Tianshu not sure.
- **No answer recorded:** A5, A6, B2, B3, B4, C1–C5, D2, E1.

## Decisions
- **Real-world demo uses red-rover**, not a Tartan\* subset. red-rover has the same AWR1843 layout as I/Q-1M, so the GRT checkpoint, trained camera model, and fusion head run unchanged. Tartan\* was ruled out for the demo: transfer to the Taiwan server, "junky" AOP checkpoint, unknown output grid, and our pipeline can't read AOP data.
- **CP final project also uses red-rover** (revised 10/1 evening): captures Po-Lin records himself, no need to adapt to the Tartan\* rig. Plan a hands-on "rig day" at WiSE Lab (Anthony Rowe's group, Tianshu's lab): fix the rig together with Tianshu, learn it, then a short test capture. Proposed week of 10/19, after E2 (Yannis, 10/7) and E3 (Matt, 10/12). Joining Tartan\* sessions is no longer needed for CP.
- Questions with no recorded answer go by email (draft in Gmail, 10/1).
- Paper contribution (C3) deferred to after 12/7.
- The 10/19 hardware gate stays.

## Action items
- [ ] Reply to Tianshu: storage / compute answer + propose meeting times
- [ ] Ask Yannis E2 at office hours (10/7)
- [ ] Raise E3 with Matt (10/12)
- [ ] Send the follow-up email to Tianshu (draft in Gmail, revised 10/1: red-rover for capstone + CP, rig day week of 10/19, course-use OK, I/Q-1M occlusion frames, papers)
- [ ] Before the rig day: read last year's CP ToF slides; list what CP needs from the test capture
