"""The C-lite store <OUT>/clite/v4 (V4_ROOT = SCOREBOARD_ROOT for the C-lite forwards and scoring): the formal v4 caches linked, its own runs/, logits/, curves/, records/, opoints.json.
Nothing formal is written. Run once: python -m explore.gate.clite_store"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from explore.gate.paths import OUT, V4  # noqa: E402

CLITE = OUT / "clite" / "v4"


def build() -> None:
    for name in ("frames", "cfar_meta", "ra", "rows", "radar_bev"):
        d = CLITE / "cache" / name
        d.parent.mkdir(parents=True, exist_ok=True)
        if not d.exists() and not d.is_symlink():
            d.symlink_to(V4 / "cache" / name)
    (CLITE / "runs").mkdir(parents=True, exist_ok=True)
    print("c-lite store:", CLITE)


if __name__ == "__main__":
    build()
