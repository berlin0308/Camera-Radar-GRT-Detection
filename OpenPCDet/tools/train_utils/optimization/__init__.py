from functools import partial

import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_sched

from .fastai_optim import OptimWrapper
from .learning_schedules_fastai import CosineWarmupLR, OneCycle, CosineAnnealing


def _split_image_backbone_params(model):
    """Split BevFusion-like detectors into image_backbone vs all other parameters."""
    if hasattr(model, 'image_backbone') and model.image_backbone is not None:
        bb_params = list(model.image_backbone.parameters())
        bb_ids = {id(p) for p in bb_params}
        other_params = [p for p in model.parameters() if id(p) not in bb_ids]
        return bb_params, other_params
    return [], list(model.parameters())


class MultiGroupIterationLR:
    """LR schedule driven by global iteration index; compatible with train_one_epoch(..., step(accumulated_iter, cur_epoch))."""

    def __init__(self, optimizer, optim_cfg, total_iters_each_epoch, start_iter=0):
        self.optimizer = optimizer
        self.decay_steps = [x * total_iters_each_epoch for x in optim_cfg.DECAY_STEP_LIST]
        self.lr_decay = float(optim_cfg.get('LR_DECAY', 0.1))
        self.min_mult = float(optim_cfg.LR_CLIP) / max(float(optim_cfg.LR), 1e-12)
        mult0 = self._mult_at_iter(start_iter)
        self.base_lrs = []
        for pg in optimizer.param_groups:
            cur = float(pg['lr'])
            self.base_lrs.append(cur / mult0 if mult0 > 1e-12 else cur)

    def _mult_at_iter(self, it):
        cur_decay = 1.0
        for decay_step in self.decay_steps:
            if it >= decay_step:
                cur_decay *= self.lr_decay
        return max(cur_decay, self.min_mult)

    def step(self, step, epoch=None):
        mult = self._mult_at_iter(step)
        for pg, base in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = base * mult


def build_optimizer(model, optim_cfg):
    ts = optim_cfg.get('TWO_STAGE_FINETUNE', None)
    use_two_stage = (
        ts is not None
        and ts.get('ENABLED', False)
        and int(ts.get('FREEZE_IMAGE_BACKBONE_EPOCHS', 0)) > 0
    )
    if use_two_stage:
        if optim_cfg.OPTIMIZER != 'adam':
            raise NotImplementedError(
                'OPTIMIZATION.TWO_STAGE_FINETUNE requires OPTIMIZER == adam so image_backbone and '
                'other modules can use separate learning rates (adam_cosineanneal uses a single flattened group).'
            )
        bb_params, other_params = _split_image_backbone_params(model)
        if len(bb_params) == 0:
            raise ValueError('TWO_STAGE_FINETUNE enabled but model has no image_backbone parameters')
        lr_other = float(optim_cfg.LR)
        lr_bb = float(ts.get('LR_IMAGE_BACKBONE', lr_other * 0.1))
        betas = tuple(optim_cfg.get('BETAS', (0.9, 0.999)))
        optimizer = optim.Adam(
            [
                {'params': other_params, 'lr': lr_other},
                {'params': bb_params, 'lr': lr_bb},
            ],
            weight_decay=optim_cfg.WEIGHT_DECAY,
            betas=betas,
        )
        return optimizer

    if optim_cfg.OPTIMIZER == 'adam':
        extra = {}
        if optim_cfg.get('BETAS', None) is not None:
            extra['betas'] = tuple(optim_cfg.BETAS)
        optimizer = optim.Adam(
            model.parameters(), lr=optim_cfg.LR, weight_decay=optim_cfg.WEIGHT_DECAY, **extra
        )
    elif optim_cfg.OPTIMIZER == 'sgd':
        optimizer = optim.SGD(
            model.parameters(), lr=optim_cfg.LR, weight_decay=optim_cfg.WEIGHT_DECAY,
            momentum=optim_cfg.MOMENTUM
        )
    elif optim_cfg.OPTIMIZER in ['adam_onecycle','adam_cosineanneal']:
        def children(m: nn.Module):
            return list(m.children())

        def num_children(m: nn.Module) -> int:
            return len(children(m))

        flatten_model = lambda m: sum(map(flatten_model, m.children()), []) if num_children(m) else [m]
        get_layer_groups = lambda m: [nn.Sequential(*flatten_model(m))]
        betas = optim_cfg.get('BETAS', (0.9, 0.99))
        betas = tuple(betas)
        optimizer_func = partial(optim.Adam, betas=betas)
        optimizer = OptimWrapper.create(
            optimizer_func, 3e-3, get_layer_groups(model), wd=optim_cfg.WEIGHT_DECAY, true_wd=True, bn_wd=True
        )
    else:
        raise NotImplementedError

    return optimizer


def build_scheduler(optimizer, total_iters_each_epoch, total_epochs, last_epoch, optim_cfg, start_iter=0):
    decay_steps = [x * total_iters_each_epoch for x in optim_cfg.DECAY_STEP_LIST]
    def lr_lbmd(cur_epoch):
        cur_decay = 1
        for decay_step in decay_steps:
            if cur_epoch >= decay_step:
                cur_decay = cur_decay * optim_cfg.LR_DECAY
        return max(cur_decay, optim_cfg.LR_CLIP / optim_cfg.LR)

    lr_warmup_scheduler = None
    total_steps = total_iters_each_epoch * total_epochs

    use_multi_group_iter_lr = optim_cfg.OPTIMIZER == 'adam' and len(optimizer.param_groups) > 1
    if use_multi_group_iter_lr:
        lr_scheduler = MultiGroupIterationLR(optimizer, optim_cfg, total_iters_each_epoch, start_iter=start_iter)
        if optim_cfg.LR_WARMUP:
            raise NotImplementedError('LR_WARMUP with TWO_STAGE_FINETUNE + adam is not supported; set LR_WARMUP: False')
        return lr_scheduler, lr_warmup_scheduler

    if optim_cfg.OPTIMIZER == 'adam_onecycle':
        lr_scheduler = OneCycle(
            optimizer, total_steps, optim_cfg.LR, list(optim_cfg.MOMS), optim_cfg.DIV_FACTOR, optim_cfg.PCT_START
        )
    elif optim_cfg.OPTIMIZER == 'adam_cosineanneal':
        lr_scheduler = CosineAnnealing(
            optimizer, total_steps, total_epochs, optim_cfg.LR, list(optim_cfg.MOMS), optim_cfg.PCT_START, optim_cfg.WARMUP_ITER
        )
    else:
        lr_scheduler = lr_sched.LambdaLR(optimizer, lr_lbmd, last_epoch=last_epoch)

        if optim_cfg.LR_WARMUP:
            lr_warmup_scheduler = CosineWarmupLR(
                optimizer, T_max=optim_cfg.WARMUP_EPOCH * len(total_iters_each_epoch),
                eta_min=optim_cfg.LR / optim_cfg.DIV_FACTOR
            )

    return lr_scheduler, lr_warmup_scheduler
