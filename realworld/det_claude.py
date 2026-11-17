"""Real capture batch A: the Claude pre-pass through the Message Batches API (docs/designs/realworld-det-labels.md §4.2; det-v1 Amendment 2).

detect/gt_claude.py (batches of 10, one source per batch, the frozen prompt and parser) and detect/gt_claude_api.py (requests, submit,
collect, re-ask, cost), unchanged, on this batch's work folder ($IQ1M_DATA/labels/det_gt/work). Only the spending cap differs: the
batch's own USD cap (configs/det_protocol_rw.yaml `claude.cap_usd`, D6) replaces det-v1's USD 200, so a submit whose estimate passes it
is refused. No consistency check (det-v1's `check`): Po-Lin's 40-item pilot measures Claude on these views instead (§4.5).
The API key is read from ~/.config/anthropic/api_key by gt_claude_api and never printed.

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 envs/grt/bin/python realworld/det_claude.py batches
  IQ1M_DATA=... envs/claudeapi/bin/python realworld/det_claude.py submit --usd-per-request 0.035 [--dry]
  IQ1M_DATA=... envs/claudeapi/bin/python realworld/det_claude.py collect --wait
  IQ1M_DATA=... envs/claudeapi/bin/python realworld/det_claude.py parse | reask | cost
"""
import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import yaml  # noqa: E402

from realworld.rw_protocol import load as load_protocol  # noqa: E402
RW = load_protocol()                                     # configs/det_protocol_rw.yaml (batch A) unless RW_PROTOCOL names another batch


def ensure_dirs(cl: Path) -> None:
    """The work folders gt_claude_api writes into: claude/raw (verbatim replies) and claude/api (submitted, usage, via). det-v1's agent
    path created raw/ before the API path existed; a fresh batch starts without it (11/15: collect failed on the first reply)."""
    for d in (cl / "raw", cl / "api"):
        d.mkdir(parents=True, exist_ok=True)


def main() -> None:
    from iq1m_paths import DATA as _DATA
    from realworld.rw_protocol import check_root, load as _load
    check_root(_load(), _DATA)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["batches", "submit", "collect", "reask", "cost", "parse"])
    p.add_argument("--usd-per-request", type=float, default=0.0)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    from detect import gt_claude as GC
    if a.cmd == "batches":
        if (GC.CL / "batches").exists() and any((GC.CL / "batches").iterdir()):
            sys.exit(f"{GC.CL / 'batches'} exists: batches are fixed once made")
        return GC.cmd_batches(argparse.Namespace(append=False))
    if a.cmd == "parse":
        return GC.cmd_parse(argparse.Namespace())
    from detect import gt_claude_api as API
    API.CAP_USD = float(RW["claude"]["cap_usd"])
    ensure_dirs(API.CL)
    os.umask(0o077)
    ns = argparse.Namespace(usd_per_request=a.usd_per_request, dry=a.dry, wait=a.wait)
    {"submit": API.cmd_submit, "collect": API.cmd_collect, "reask": API.cmd_reask, "cost": API.cmd_cost}[a.cmd](ns)


if __name__ == "__main__":
    main()
