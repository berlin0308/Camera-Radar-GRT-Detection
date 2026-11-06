"""Approved budgets and hard stops of the scoreboard stores. Kept out of store.CODE_FILES: a budget decides when a run stops, never a model or a logit.

v31 (eng/baselines-clean-split): 100 GPU-h and 300 GB approved 2026-11-05; disk raised to 400 GB by Po-Lin on 2026-11-06.
"""
from scoreboard.defs import PROFILE

GPU_BUDGET_H, DISK_BUDGET_GB = (100.0, 400.0) if PROFILE == "v31" else (40.0, 500.0)
GPU_STOP_H, DISK_STOP_GB = (95.0, 385.0) if PROFILE == "v31" else (38.0, 480.0)     # hard stops, below the approved budget
