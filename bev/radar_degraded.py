"""GRT's `nrdk.roverd.Spectrum` with a degradation applied to the raw I/Q first.

Swap it into a GRT hydra config in place of `nrdk.roverd.Spectrum` (the `rsp` node of
`transforms.sample`), the same way `bev/lidar_to_bev.py` replaces the LiDAR transform; see
`bev/grt_to_bev.py --degrade`. The output keeps 256 range bins and the original range resolution,
so the LiDAR ground truth (which reads both from the spectrum) is unchanged.
"""
import dataclasses
from typing import Any, Mapping

import numpy as np
from nrdk.roverd import Spectrum
from xwr.rsp.generic import iq_from_iiqq

from augment.radar_degrade import RadarDegradation


class DegradedSpectrum(Spectrum):
    def __init__(self, condition: str, level: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.degradation = RadarDegradation(condition, level)

    def __call__(self, iq, aug: Mapping[str, Any] = {}):
        cplx = iq_from_iiqq(np.asarray(iq.iq))  # [batch, t, chirps, tx, rx, samples]
        res = float(np.asarray(iq.range_resolution).reshape(-1)[0])
        out = np.empty_like(cplx)
        for b in range(cplx.shape[0]):
            for t in range(cplx.shape[1]):
                out[b, t] = self.degradation(cplx[b, t], res, float(iq.timestamps[b, t]))
        return super().__call__(dataclasses.replace(iq, iq=out), aug)
