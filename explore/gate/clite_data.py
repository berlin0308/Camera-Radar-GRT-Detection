"""Items for C-lite: camera image, GRT map and CFAR meta of one (trace, row, spec), clean for training / validation, any v4 row for testing. Reads the v4 store like
sbev.data.RowSet (Sources, unchanged) and returns both radar inputs at once."""
import numpy as np
import torch
from torch.utils.data import Dataset

from sbev.data import Sources


class BothRadarSet(Dataset):
    def __init__(self, items: list, order=None) -> None:
        self.items = items
        self.order = np.arange(len(items)) if order is None else np.asarray(order)
        self.src = None

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, j: int):
        if self.src is None:
            self.src = Sources("cfar")
        t, row, spec = self.items[int(self.order[j])]
        img = torch.from_numpy(self.src.image(t, row, spec["camera"])).permute(2, 0, 1)
        grt = torch.from_numpy(self.src.prob(t, row, spec["radar"]))
        meta = torch.from_numpy(self.src.meta(t, row, spec["radar"]))
        gt = torch.from_numpy(self.src.gt(t, row))
        return img, grt, meta, gt, spec["keep_cam"], spec["keep_rad"]
