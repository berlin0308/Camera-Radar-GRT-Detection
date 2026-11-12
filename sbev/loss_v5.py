"""Protocol v5 loss (docs/designs/v5-detection-first.md section 3.1; configs/v5_detection.yaml `network.loss`).

  occupancy  Track A's term, unchanged: sbev.train.official_ce on segmentation channel 0 resampled to the polar FOV grid, with Segnet's `ce_weight`
             (10 x BCE(pos_weight 2.13) / exp(ce_weight) + 0.5 ce_weight).
  masks      Simple-BEV's BCE (pos_weight 2.13, mean over cells) on the VRU and vehicle channels, in the same form as the occupancy term with the one new
             learned log-variance `mask_weight`: 10 x BCE / exp(mask_weight) + 0.5 mask_weight. The factor 10 and the 1/exp form copy train_nuscenes.py's
             segmentation term (the official recipe has a single segmentation BCE); ASSUMED, as the design adds a second segmentation term.
  centre     official balanced MSE (train_nuscenes.balanced_mse_loss: mean of the positive (gt > 0.5) and negative (gt < 0.5) cell means) x 1 / (2 exp(center_weight))
             + 0.5 center_weight.
  offset     official L1 summed over (X, Z), masked mean over the footprint union x 1 / (2 exp(offset_weight)) + 0.5 offset_weight.
Object terms use only the samples of the micro-batch whose frame a VoxelNeXt run covered (`has_obj`; configs/v5_detection.yaml frames_without_voxelnext_run:
occupancy_loss_only). A frame the run covered with no box has empty targets and counts. When no sample of a micro-batch has targets, the object terms and
their log-variance terms are left out of that micro-batch (adding only 0.5 w with no data term would drive the learned weights down for no reason). All
log-variances start at 0 and are logged (`components`).
"""
import torch
import torch.nn.functional as F

from sbev.model import FOV_COLS
from sbev.train import CE_FACTOR, POS_WEIGHT, official_ce

EPS = 1e-6                      # third_party/simple_bev/utils/basic.EPS


def reduce_masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """utils.basic.reduce_masked_mean (dim=None): sum(x mask) / (EPS + sum(mask)), same shapes."""
    assert x.shape == mask.shape, (x.shape, mask.shape)
    return (x * mask).sum() / (EPS + mask.sum())


def balanced_mse(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """train_nuscenes.balanced_mse_loss with a valid mask."""
    mse = F.mse_loss(pred, gt, reduction="none")
    pos = reduce_masked_mean(mse, gt.gt(0.5).float() * valid)
    neg = reduce_masked_mean(mse, gt.lt(0.5).float() * valid)
    return (pos + neg) * 0.5


def mask_bce(logits: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """SimpleLoss(2.13): BCE with pos_weight, masked mean over the valid cells."""
    loss = F.binary_cross_entropy_with_logits(logits, gt, pos_weight=torch.tensor(POS_WEIGHT, device=logits.device), reduction="none")
    return reduce_masked_mean(loss, valid)


def loss_v5(model, out: dict, gt_polar: torch.Tensor, mask: torch.Tensor, centre: torch.Tensor, offset: torch.Tensor, has_obj: torch.Tensor) -> tuple:
    """out: SimpleBEVDet.forward's dict. gt_polar bool [B, 1024, 256]; mask [B, 2, Z, X]; centre [B, Z, X]; offset [B, 2, Z, X]; has_obj [B] (0 / 1).
    -> (total, {name: float}) with every term and every log-variance."""
    net = model.net
    total = official_ce(out["occ"].float(), gt_polar[:, FOV_COLS], net.ce_weight)
    comp = {"occ": total.detach(), "ce_weight": net.ce_weight.detach(), "mask_weight": model.mask_weight.detach(),
            "center_weight": net.center_weight.detach(), "offset_weight": net.offset_weight.detach(), "obj_samples": has_obj.sum().detach()}
    if bool(has_obj.any()):
        B = has_obj.shape[0]
        v = has_obj.float().reshape(B, 1, 1, 1)
        seg = out["seg"].float()
        m = mask.float()
        l_mask = mask_bce(seg[:, 1:3], m, v.expand_as(m))
        c = centre.float()[:, None]
        l_centre = balanced_mse(out["centre"].float(), c, v.expand_as(c))
        l1 = (out["offset"].float() - offset.float()).abs().sum(dim=1, keepdim=True)
        union = (m.amax(dim=1, keepdim=True) * v)
        l_offset = reduce_masked_mean(l1, union)
        total = total + CE_FACTOR * l_mask / torch.exp(model.mask_weight) + 0.5 * model.mask_weight
        total = total + l_centre / (2 * torch.exp(net.center_weight)) + 0.5 * net.center_weight
        total = total + l_offset / (2 * torch.exp(net.offset_weight)) + 0.5 * net.offset_weight
        comp.update({"mask": l_mask.detach(), "centre": l_centre.detach(), "offset": l_offset.detach()})
    return total, comp
