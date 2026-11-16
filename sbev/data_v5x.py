"""v5 extra 1, C+R-tok inputs (docs/designs/v5-extra-rtok.md section 3): GRT occ2d decoder tokens of the same radar frame C+R-GRT's map comes from.

Token sources, all under DATA/cache/grt_tokens/occ2d_small, row = the radar cache row (radar_bev/<variant>/<trace>/prob.npy):
  clean    clean/<trace>/tokens.npy (full trace: the development traces) or scale/clean/<trace>/{tokens,rows}.npy (the T2 rows of GRT's training traces)
  rain, snow, mud S1-S4   v5/<cond>/<trace>/{tokens,rows}.npy (eng-det-protocol's R-tok weather export under configs/degradation_v5.yaml)
  smoke S1-S4             v5x/<cond>/<trace>/{tokens,rows}.npy (this addendum's export, same tool and config)
Degraded folders must carry v5_degradation.json with the sha256 of configs/degradation_v5.yaml. Every read goes through refuse_final.
New file only: sbev/data_v5.py is not edited; RowSetV5x is RowSetV5 with these sources.
"""
import json

import numpy as np
import torch

from sbev.data_v5 import RowSetV5, SourcesV5

DEGRADED_FAMILIES = {"rain": "v5", "snow": "v5", "mud": "v5", "smoke": "v5x"}


def tok_root():
    from iq1m_paths import DATA
    return DATA / "cache/grt_tokens/occ2d_small"


def degradation_sha() -> str:
    from sbev.common_v5 import DEGRADATION_V5, config_sha256
    return config_sha256(DEGRADATION_V5)


class TokStore:
    """(variant, trace) -> memory-mapped tokens and a row index; nothing is held in RAM."""

    def __init__(self) -> None:
        self._open = {}

    def folder(self, v: str, t: str):
        from fusion.dev_split import refuse_final
        t = refuse_final([t])[0]
        root = tok_root()
        if v == "clean":
            full = root / "clean" / t
            return (full, False) if (full / "tokens.npy").exists() else (root / "scale/clean" / t, True)
        fam = v.rsplit("_s", 1)[0]
        if fam not in DEGRADED_FAMILIES:
            raise KeyError(f"no token source for radar variant {v}")
        return root / DEGRADED_FAMILIES[fam] / v / t, True

    def _get(self, v: str, t: str):
        if (v, t) not in self._open:
            d, has_rows = self.folder(v, t)
            if v != "clean":
                stamp = d / "v5_degradation.json"
                if not stamp.exists() or json.loads(stamp.read_text())["sha256"] != degradation_sha():
                    raise SystemExit(f"{d}: not stamped with configs/degradation_v5.yaml's sha256")
            tok = np.load(d / "tokens.npy", mmap_mode="r")
            index = None
            if has_rows:
                rows = np.load(d / "rows.npy")
                index = {int(r): i for i, r in enumerate(rows)}
                assert len(index) == len(rows) == tok.shape[0], f"{d}: rows.npy does not match tokens.npy"
            self._open[(v, t)] = (tok, index)
        return self._open[(v, t)]

    def has(self, v: str, t: str, row: int) -> bool:
        tok, index = self._get(v, t)
        return row < tok.shape[0] if index is None else row in index

    def __call__(self, v: str, t: str, row: int) -> np.ndarray:
        """fp16 [1024, 512] tokens of one row."""
        tok, index = self._get(v, t)
        i = row if index is None else index.get(int(row))
        if i is None or i >= tok.shape[0]:
            raise KeyError(f"tokens {v}/{t}: row {row} missing")
        return np.array(tok[i])                  # a copy: the memory map is read-only


class SourcesV5x(SourcesV5):
    def __init__(self, radar: str, grt5_set: str | None = None) -> None:
        super().__init__(radar, grt5_set)
        self.tokens = TokStore()

    def radar_input(self, t: str, row: int, v: str):
        if self.radar == "tok":
            return torch.from_numpy(self.tokens(v, t, row))
        return super().radar_input(t, row, v)


class RowSetV5x(RowSetV5):
    """RowSetV5 whose sources also serve tokens (radar kind "tok")."""

    def __getitem__(self, j: int):
        if self.src is None:
            from sbev.data_v5 import Targets
            self.src, self.tg = SourcesV5x(self.radar, self.grt5_set), Targets()
        return super().__getitem__(j)


def stored_prob(v: str, t: str, row: int) -> np.ndarray:
    """uint8 [1024, 256] GRT probability that C+R-GRT reads for (variant, trace, row): the formal clean cache, or the v5 store's variant."""
    return SourcesV5("grt").prob(t, row, v)


def unpatched_prob(tok: np.ndarray) -> np.ndarray:
    """sigmoid(Wt + b) with GRT's frozen unpatch, rearranged to [1024, 256] (detect/rtok.py check_alignment's layout)."""
    from detect.rtok import unpatch
    w, b = unpatch()
    q = torch.sigmoid(torch.from_numpy(tok.astype(np.float32)) @ w.T + b).numpy()      # [1024 tokens, 256]
    return q.reshape(64, 16, 16, 16).transpose(0, 2, 1, 3).reshape(1024, 256)


def check_tokens(keys_by_variant: dict, tol: float = 3.0, per_trace: int = 6, verbose: bool = False) -> list:
    """keys_by_variant {variant: [(trace, row)]} -> one line per (variant, trace) checked. Raises if a row has no tokens, or if sigmoid(Wt + b) differs from the
    stored probability C+R-GRT reads by `tol` of 255 levels or more on any checked row (the token is not the same frame, or not the same degradation)."""
    store, lines = TokStore(), []
    for v, keys in sorted(keys_by_variant.items()):
        by = {}
        for t, r in keys:
            by.setdefault(t, []).append(int(r))
        for t, rows in sorted(by.items()):
            missing = [r for r in rows if not store.has(v, t, r)]
            if missing:
                raise SystemExit(f"tokens {v}/{t}: {len(missing)} of {len(rows)} rows missing (first {missing[:5]})")
            pick = [rows[int(k)] for k in np.linspace(0, len(rows) - 1, per_trace).round()]
            worst = max(float(np.abs(unpatched_prob(store(v, t, r)) * 255 - stored_prob(v, t, r).astype(np.float32)).max()) for r in pick)
            if worst >= tol:
                raise SystemExit(f"tokens {v}/{t}: sigmoid(Wt + b) differs from the stored probability by {worst:.1f} levels (rows {pick})")
            lines.append(f"{v} {t}: {len(rows)} rows present, max |sigmoid(Wt+b) - prob| = {worst:.2f} / 255 on rows {pick}")
            if verbose:
                print(lines[-1], flush=True)
    return lines


def needed_keys(fold: str = "fifth") -> dict:
    """{variant: [(trace, row)]} every token C+R-tok reads on a fold: the clean training and validation frames (sbev.data.items_of), and the test label rows
    under each radar variant of the 39 v5 rows (clean covers night, the radar-clean rows and camera_absent)."""
    from sbev.data import items_of
    from sbev.data_v5 import row_spec_v5
    from sbev.forward_v5 import test_rows_of_v5
    from sbev.forward_v5x import label_rows
    train, val, _ = items_of(fold)
    out = {"clean": [(t, int(r)) for t, r, _ in train + val]}
    test = [(t, int(r)) for t, rows in label_rows(fold).items() for r in rows]
    for name, _ in test_rows_of_v5("cr_grt"):
        s = row_spec_v5(name)
        if s["keep_rad"]:
            out.setdefault(s["radar"], []).extend(test)
    return {v: sorted(set(k)) for v, k in out.items()}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="C+R-tok token checks")
    ap.add_argument("what", choices=["check", "rows"])
    ap.add_argument("--fold", default="fifth")
    ap.add_argument("--rows-dir", help="rows: write <rows-dir>/<trace>/<variant>.npy for the smoke variants (bev/grt_tokens_rows.py's input)")
    a = ap.parse_args()
    keys = needed_keys(a.fold)
    if a.what == "rows":
        from pathlib import Path
        for v in (f"smoke_s{k}" for k in (1, 2, 3, 4)):
            by = {}
            for t, r in keys[v]:
                by.setdefault(t, []).append(r)
            for t, rows in by.items():
                p = Path(a.rows_dir) / t / f"{v}.npy"
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, np.array(sorted(rows), np.int64))
                print(f"{p}: {len(rows)} rows")
    else:
        print(f"{sum(len(k) for k in keys.values())} token reads over {len(keys)} radar variants")
        check_tokens(keys, verbose=True)
        print("TOKENS OK")
