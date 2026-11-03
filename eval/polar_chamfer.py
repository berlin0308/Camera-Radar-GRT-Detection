"""nrdk's PolarChamfer2D without the full pairwise distance matrix (10/08).

nrdk (pinned @682b4fb, not edited) builds the whole [n_pred, n_gt] distance matrix per frame; a dense prediction
(e.g. thresholds -5 / -6 in fusion/pick_threshold.py) then needs a few GiB and hit CUDA OOM on the shared GPUs
(P0.4, 10/07). This subclass computes the same per-point minima in row chunks with the same arithmetic, so the
values are identical (min is exact; the per-pair distance is the same expression), and only the memory changes.
Drop-in: `from eval.polar_chamfer import PolarChamfer2D`.

  python eval/polar_chamfer.py      # self-check: bit-identical to nrdk on random, sparse, dense and empty grids
"""
import torch
from nrdk.metrics import PolarChamfer2D as _NrdkPolarChamfer2D

CHUNK_ELEMS = 2**25  # pairs per chunk (x 2 coords x 4 B = 256 MiB of differences)


class PolarChamfer2D(_NrdkPolarChamfer2D):
    def _forward(self, x, y):
        pts_x, pts_y = self.as_points(x), self.as_points(y)
        if pts_x.shape[0] == 0 or pts_y.shape[0] == 0:
            return torch.full((), self.on_empty, device=x.device)
        rows = max(1, CHUNK_ELEMS // pts_y.shape[0])
        d1 = torch.full((pts_y.shape[0],), float("inf"), dtype=pts_x.dtype, device=pts_x.device)
        d2 = []
        for i in range(0, pts_x.shape[0], rows):
            dist = self.distance(pts_x[i:i + rows], pts_y)
            d1 = torch.minimum(d1, torch.min(dist, dim=0).values)
            d2.append(torch.min(dist, dim=1).values)
        d2 = torch.cat(d2)
        if self.mode == "modhausdorff":
            return torch.median(torch.concatenate([d1, d2]))
        elif self.mode == "chamfer":
            return (torch.mean(d1) + torch.mean(d2)) / 2
        else:  # "hausdorff"
            return torch.max(torch.concatenate([d1, d2]))


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    cases = [torch.rand(4, 1024, 256, generator=g) < p for p in (0.001, 0.02, 0.2)]
    cases.append(torch.zeros(4, 1024, 256, dtype=torch.bool))
    for mode in ("chamfer", "hausdorff", "modhausdorff"):
        ref, new = _NrdkPolarChamfer2D(mode=mode), PolarChamfer2D(mode=mode)
        for chunk in (2**25, 1000):  # default and a tiny chunk (forces many chunks)
            CHUNK_ELEMS = chunk  # module global read by _forward
            for pred in cases:
                gt = cases[1]
                if pred.float().mean() > 0.1 and mode != "chamfer":
                    continue  # dense case: compared in chamfer mode only (nrdk's full matrix is slow on CPU)
                assert torch.equal(ref(pred, gt), new(pred, gt)), (mode, chunk, pred.float().mean())
    assert CHUNK_ELEMS == 1000  # the tiny-chunk pass really ran
    print("self-check ok: identical to nrdk on sparse / dense / empty grids, 3 modes, 2 chunk sizes")
