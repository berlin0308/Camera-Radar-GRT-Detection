"""EXPLORATORY: GRT's `nrdk.roverd.Spectrum` with explore/rain_parts.py's partial degradation and / or normaliser on the raw I/Q first.

Swapped into the GRT hydra config in place of `nrdk.roverd.Spectrum`, as bev/radar_degraded.DegradedSpectrum is (explore/rain_mechanism.py forward).
"""
import dataclasses
from typing import Any, Mapping

import numpy as np
from nrdk.roverd import Spectrum
from xwr.rsp.generic import iq_from_iiqq

from explore.gate.normaliser import COMPONENTS, Normaliser, PartialDegradation, load_ref


class ExploreSpectrum(Spectrum):
    def __init__(self, condition: str = "none", level: int = 0, keep: str = "all", norm: str = "none", ref: str = "", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        parts = COMPONENTS if keep == "all" else tuple(keep.split("+"))
        self.deg = None if condition == "none" else PartialDegradation(condition, int(level), parts)
        self.norm = None if norm == "none" else Normaliser(norm, load_ref(ref))

    def __call__(self, iq, aug: Mapping[str, Any] = {}):
        cplx = iq_from_iiqq(np.asarray(iq.iq))  # [batch, t, chirps, tx, rx, samples]
        res = float(np.asarray(iq.range_resolution).reshape(-1)[0])
        out = np.empty_like(cplx)
        for b in range(cplx.shape[0]):
            for t in range(cplx.shape[1]):
                f = cplx[b, t]
                if self.deg is not None:
                    f = self.deg(f, res, float(iq.timestamps[b, t]))
                if self.norm is not None:
                    f = self.norm(f)
                out[b, t] = f
        return super().__call__(dataclasses.replace(iq, iq=out), aug)
