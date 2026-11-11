"""configs/degradation_v5.yaml (Protocol v5 section 5.1): a full copy of configs/degradation.yaml with exactly five radar keys set to [0, 0, 0, 0], and nothing else changed."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CHANGED = {"radar.rain.cover_two_way_db", "radar.rain.phase_error_deg", "radar.snow.cover_two_way_db", "radar.snow.phase_error_deg", "radar.mud.phase_error_deg"}


def leaves(d, prefix=""):
    """Nested mapping -> {dotted key: value} (lists are leaves)."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(leaves(v, key + "."))
        else:
            out[key] = v
    return out


class DegradationV5(unittest.TestCase):
    def setUp(self):
        self.v4 = leaves(yaml.safe_load(open(REPO / "configs/degradation.yaml")))
        self.v5 = leaves(yaml.safe_load(open(REPO / "configs/degradation_v5.yaml")))

    def test_same_keys(self):
        self.assertEqual(set(self.v4), set(self.v5))

    def test_diff_is_exactly_the_five_keys(self):
        diff = {k for k in self.v4 if self.v4[k] != self.v5[k]}
        self.assertEqual(diff, CHANGED)

    def test_changed_keys_are_zero_and_were_not(self):
        for k in CHANGED:
            self.assertEqual(self.v5[k], [0, 0, 0, 0], k)
            self.assertNotEqual(self.v4[k], [0, 0, 0, 0], k)

    def test_sourced_terms_kept(self):
        for k in ("radar.rain.k", "radar.rain.alpha", "radar.rain.eta_a", "radar.rain.eta_b", "radar.snow.eta_a", "radar.mud.cover_two_way_db", "radar.smoke.gamma_db_km"):
            if k in self.v4:
                self.assertEqual(self.v5[k], self.v4[k], k)
        self.assertEqual(self.v5["radar.mud.cover_two_way_db"], [2.0, 12.0, 30.0, 60.0])

    def test_radar_degrade_reads_the_override_only_through_the_variable(self):
        """augment/radar_degrade.py picks the file from IQ1M_DEGRADATION_CONFIG at import; without it, the v4 file (a fresh interpreter each time)."""
        code = ("from augment.radar_degrade import RadarDegradation as R; d = R('rain', 4); m = R('mud', 2); "
                "print(d.cover_db, d.phase_deg, m.cover_db, m.phase_deg)")
        env = {k: v for k, v in os.environ.items() if k != "IQ1M_DEGRADATION_CONFIG"}
        v4 = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, check=True).stdout.split()
        v5 = subprocess.run([sys.executable, "-c", code], cwd=REPO, env={**env, "IQ1M_DEGRADATION_CONFIG": str(REPO / "configs/degradation_v5.yaml")},
                            capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual([float(x) for x in v4], [8.0, 20.0, 12.0, 15.0])
        self.assertEqual([float(x) for x in v5], [0.0, 0.0, 12.0, 0.0])


if __name__ == "__main__":
    unittest.main()
