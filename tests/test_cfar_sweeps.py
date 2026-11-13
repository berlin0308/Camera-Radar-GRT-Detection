"""CFAR with meta and 5-sweep accumulation (bev/cfar_to_bev.py --meta, bev/cfar_sweeps.py, sbev/radar_meta.py; protocol v4)."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from bev import cfar_sweeps as S  # noqa: E402
from sbev import radar_meta as RM  # noqa: E402

DATA = Path(os.environ.get("IQ1M_DATA", REPO.parent / "data_s4"))
CFAR_PY = REPO.parent / "envs/cfar/bin/python"
HAS_DATA = (DATA / "iq1m/outdoor/fifth/_radar/pose.npz").exists() and (DATA / "scoreboard_v31/cache/rcfar/clean/outdoor/fifth/occ.npy").exists()


def fake_store(tmp: Path, frames: list, dets: list, rts: list) -> S.MetaStore:
    np.save(tmp / "frames.npy", np.array(frames, np.int64))
    np.save(tmp / "rts.npy", np.array(rts, np.float64))
    np.save(tmp / "offs.npy", np.concatenate([[0], np.cumsum([len(d) for d in dets])]).astype(np.int64))
    np.save(tmp / "dets.npy", np.concatenate(dets).astype(np.float32))
    np.save(tmp / "rows.npy", np.array([0]))
    return S.MetaStore(tmp)


def fake_pose(tmp: Path, ts, xy, yaw) -> S.Pose:
    rot = np.zeros((len(ts), 3, 3))
    rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = np.cos(yaw), -np.sin(yaw), np.sin(yaw), np.cos(yaw), 1
    np.savez(tmp / "pose.npz", t=ts, pos=np.c_[xy, np.zeros(len(ts))], rot=rot)
    return S.Pose(tmp / "pose.npz", ts)


class Accumulate(unittest.TestCase):
    def test_a_static_point_lands_on_itself_after_compensation(self):
        """A world point seen from a moving, turning sensor is at one place in the reference frame in every sweep (and not without compensation)."""
        world = np.array([[8.0, 3.0], [12.0, -4.0]])
        n, ts = 5, 100.0 + 0.05 * np.arange(5)
        xy = np.c_[0.08 * np.arange(n), 0.01 * np.arange(n)]
        yaw = np.radians(1.2) * np.arange(n)
        with tempfile.TemporaryDirectory() as d:
            dets = []
            for k in range(n):       # the point in sweep k's own sensor frame
                c, s = np.cos(yaw[k]), np.sin(yaw[k])
                dx, dy = world[:, 0] - xy[k, 0], world[:, 1] - xy[k, 1]
                p = np.c_[c * dx + s * dy, -s * dx + c * dy]
                dets.append(np.c_[p, np.zeros(2), np.full(2, 90.0), np.zeros(2), np.zeros(2)])
            st = fake_store(Path(d), list(range(10, 10 + n)), dets, ts)
            pose = S.Pose.__new__(S.Pose)
            pose.ts, pose.x, pose.y, pose.yaw, pose.valid = np.concatenate([np.zeros(10), ts]), np.concatenate([np.zeros(10), xy[:, 0]]), np.concatenate([np.zeros(10), xy[:, 1]]), \
                np.concatenate([np.zeros(10), yaw]), np.ones(10 + n, bool)
            acc = S.accumulate(st, pose, 10 + n - 1, sweeps=5)
            self.assertEqual(len(acc), 10)
            ref = dets[-1][:, :2]
            for p in acc[:, :2].reshape(5, 2, 2):
                np.testing.assert_allclose(p, ref, atol=1e-5)
            raw = S.accumulate(st, pose, 10 + n - 1, sweeps=5, compensate=False)
            self.assertGreater(np.abs(raw[:, :2].reshape(5, 2, 2) - ref).max(), 0.2)
            np.testing.assert_allclose(acc[:, 6].reshape(5, 2)[:, 0], 0.05 * np.arange(4, -1, -1), atol=1e-9)     # dt: oldest first

    def test_frames_without_a_pose_are_left_out(self):
        with tempfile.TemporaryDirectory() as d:
            st = fake_store(Path(d), [0, 1, 2], [np.ones((2, 6)), np.ones((3, 6)), np.ones((4, 6))], [0.0, 0.05, 0.10])
            pose = S.Pose.__new__(S.Pose)
            pose.ts, pose.x, pose.y, pose.yaw, pose.valid = np.arange(3) * 0.05, np.zeros(3), np.zeros(3), np.zeros(3), np.array([True, False, True])
            self.assertEqual(len(S.accumulate(st, pose, 2, sweeps=3)), 4 + 2)        # frame 1 has no pose
            pose.valid[2] = False                                                    # a reference frame without one: itself only
            self.assertEqual(len(S.accumulate(st, pose, 2, sweeps=3)), 4)

    def test_pose_interpolation_and_range(self):
        with tempfile.TemporaryDirectory() as d:
            ts = np.array([0.0, 1.0, 2.0])
            p = fake_pose(Path(d), ts, np.c_[ts, 0 * ts], np.array([0.0, 0.5, 1.0]))
            q = S.Pose(Path(d) / "pose.npz", np.array([0.5, 1.5, 5.0]))
            np.testing.assert_allclose(q.x, [0.5, 1.5, 2.0])
            np.testing.assert_allclose(q.yaw, [0.25, 0.75, 1.0])
            self.assertEqual(q.valid.tolist(), [True, True, False])
            del p


class Voxels(unittest.TestCase):
    def test_voxelise(self):
        pts = np.array([[10.02, 1.02, 0, 100.0, 0.7, 20.0, 0.2],     # old, same voxel as the next
                        [10.04, 1.04, 0, 95.0, -0.5, 10.0, 0.0],     # newest: owns the voxel
                        [-3.0, 0.0, 0, 90.0, 0.0, 5.0, 0.0],          # behind the sensor: out of the grid
                        [5.0, -50.0, 0, 90.0, 0.0, 5.0, 0.0]], np.float32)   # far to the right: out
        v = RM.voxelise(pts)
        self.assertEqual(v.shape, (4, RM.Z, RM.X))
        self.assertEqual(int(v[0].sum()), 1)
        iz, ix = map(int, np.argwhere(v[0] > 0)[0])
        self.assertEqual((iz, ix), (100, 181))        # y = +1 m is left: x_grid = -y
        self.assertAlmostEqual(float(v[1, iz, ix]), 0.5, places=5)
        self.assertAlmostEqual(float(v[2, iz, ix]), -0.5, places=5)
        self.assertAlmostEqual(float(v[3, iz, ix]), 0.0, places=5)
        self.assertEqual(float(RM.voxelise(np.zeros((0, 7), np.float32)).sum()), 0.0)


@unittest.skipUnless(HAS_DATA and CFAR_PY.exists(), "needs the data root and envs/cfar")
class RealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.rows = np.array([400, 404, 2000, 6000])
        np.save(Path(cls.tmp.name) / "rows.npy", cls.rows)
        subprocess.run([str(CFAR_PY), "bev/cfar_to_bev.py", "--meta", "--rows", str(Path(cls.tmp.name) / "rows.npy"), "--sweeps", "5", "--az-sign", "-1", "--jobs", "2",
                        "--out", str(Path(cls.tmp.name) / "meta"), "--traces", "outdoor/fifth"], cwd=REPO, check=True, capture_output=True, env=os.environ | {"IQ1M_DATA": str(DATA)})
        cls.store = S.MetaStore(Path(cls.tmp.name) / "meta/outdoor/fifth")
        ts = np.fromfile(DATA / "iq1m/outdoor/fifth/radar/ts", dtype="f8")
        cls.idx = np.searchsorted(ts, np.load(DATA / "cache/lidar_bev/clean/outdoor/fifth/ts.npy"))
        cls.pose = S.Pose(DATA / "iq1m/outdoor/fifth/_radar/pose.npz", ts)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_meta_detections_are_the_v31_cells(self):
        """The reference frame's detections, binned as bev/cfar_to_bev.to_bev does, are exactly protocol v3.1's R (CFAR) map: only meta is added."""
        ref = np.load(DATA / "scoreboard_v31/cache/rcfar/clean/outdoor/fifth/occ.npy", mmap_mode="r")
        res = 0.08737720774357578
        for row in self.rows[:3]:
            d = self.store.frame(self.idx[row])
            occ = np.zeros((1024, 256), bool)
            r, az = np.hypot(d[:, 0], d[:, 1]), -np.degrees(np.arctan2(d[:, 1], d[:, 0]))
            ir, ia = np.floor(r / res).astype(int), np.rint((az + 90) / 180 * 1023).astype(int)
            ok = (ir > 0) & (ir < 256) & (ia >= 0) & (ia < 1024)
            occ[ia[ok], ir[ok]] = True
            np.testing.assert_array_equal(occ, np.unpackbits(np.asarray(ref[row // 4]), axis=-1, count=256).astype(bool))
            self.assertTrue(np.isfinite(d).all() and (d[:, 3] > 60).all(), "power in dB")

    def test_compensation_brings_strong_returns_closer(self):
        """On real frames the compensated previous sweep is nearer to the reference sweep's returns than the uncompensated one (6-12 m, strong returns)."""
        from scipy.spatial import cKDTree
        res = {True: [], False: []}
        for row in self.rows:
            j = self.idx[row]
            r = self.store.frame(j)
            r = r[(np.hypot(r[:, 0], r[:, 1]) > 6) & (np.hypot(r[:, 0], r[:, 1]) < 12)]
            tree = cKDTree(r[:, :2])
            for comp in (True, False):
                a = S.accumulate(self.store, self.pose, j, 5, compensate=comp)
                old = a[a[:, 6] > 0.15]                      # the oldest sweep (dt = 0.2 s)
                rr = np.hypot(old[:, 0], old[:, 1])
                old = old[(rr > 6) & (rr < 12)]
                old = old[old[:, 3] > np.percentile(old[:, 3], 50)]
                res[comp].append(np.median(tree.query(old[:, :2])[0]))
        self.assertLess(np.mean(res[True]), np.mean(res[False]))


if __name__ == "__main__":
    unittest.main()
