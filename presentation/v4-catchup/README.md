# Protocol v4 catch-up deck (for Po-Lin, 2026-11-11)

Separate from the oral deck (`design/oral-1120`, for Matt 11/16). One section per test since Protocol v4: asked (with date) · ran and cost · result with CIs · likely cause (hypothesis vs measured) and next analysis. Then the latest metric tables, patterns to insights, how to dig deeper.

- Artifact (private; Po-Lin shares): https://claude.ai/artifact/7TWmT6dWux3ayp2zhs1EjR (43 slides; round 2 on Po-Lin's 11/11 comments: new slides on what counts as degraded, a rain sample frame, and what unfreezing could show; explanation cards in mixed Chinese/English)
- `docparse.py`: parsers of the merged docs; every table number goes through it. `make_figs.py`: nine new figures (CPU); `make_rain_sample.py`: the rain sample frame (CPU, reads data_s4 caches), `figs/numbers.json` records what was drawn. `build_deck.py`: writes `project/deck.json` and `project/slides/*.html`. `render_deck.py`: local Firefox render check (an approximation of the Slides runtime; the real viewer was not used).
- Reused from the oral deck (copied PNGs): `t_heat`, `t_curves`, `t_real`, `real_night_frame_crop`, `real_day_frame_crop`; all derive from the merged docs and `docs/figures/v4-realworld/`.
- Numbers not in a merged doc: Explore numbers (Notion pages, cited per slide), phi in simulation (`data_s4/results/v4_amend/controls.md`), the "who fails decides who wins" correlation (derived here, labelled), GPU-h and cost ranges (estimates).
- Not touched: final folds, `GRT/nrdk`, the oral deck.

```
envs/grt/bin/python presentation/v4-catchup/make_figs.py --font-dir <Fira ttf folder>
envs/grt/bin/python presentation/v4-catchup/build_deck.py --root <folder>
DECK_PROJECT=<folder>/project envs/grt/bin/python presentation/v4-catchup/render_deck.py --font-dir <Fira ttf folder> --out <pngs>
```
