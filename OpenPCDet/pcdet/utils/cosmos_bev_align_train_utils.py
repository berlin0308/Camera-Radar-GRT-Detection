"""Freeze / unfreeze helpers for Cosmos BEV-align training (optional)."""
import torch.nn as nn


def _iter_trainable_named_modules(model):
    if isinstance(model, nn.parallel.DistributedDataParallel):
        yield from model.module.named_modules()
    else:
        yield from model.named_modules()


def apply_cosmos_bev_align_partial_freeze(model, freeze_image_backbone: bool = True, logger=None):
    """
    When freeze_image_backbone: set requires_grad=False on Swin (image_backbone).
    Other modules remain trainable (caller should match optimizer param groups if needed).
    """
    root = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
    if not hasattr(root, 'image_backbone'):
        if logger is not None:
            logger.info('cosmos_bev_align: model has no image_backbone; skip freeze')
        return
    frozen = 0
    for p in root.image_backbone.parameters():
        if freeze_image_backbone:
            p.requires_grad = False
            frozen += p.numel()
        else:
            p.requires_grad = True
    if logger is not None:
        logger.info(
            'cosmos_bev_align: image_backbone requires_grad=%s (~%d params)'
            % (not freeze_image_backbone, frozen if freeze_image_backbone else 0)
        )
