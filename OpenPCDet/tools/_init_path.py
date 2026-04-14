import os
import sys

# Repo root (OpenPCDet/). Do not use cwd-relative "../": running
# `python tools/train.py` from OpenPCDet makes "../" the parent repo, so
# `from test import ...` can wrongly import a stray top-level test.py (e.g. carla).
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)