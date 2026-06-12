import _init_path
import argparse
import copy
import datetime
import glob
import os
from pathlib import Path

from easydict import EasyDict
from test import repeat_eval_ckpt

import torch
import torch.nn as nn
from tensorboardX import SummaryWriter

from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file
from pcdet.datasets import build_dataloader
from pcdet.datasets.mixed_dual_domain_loader import MixedDualDomainTrainingWrapper
from pcdet.models import build_network, model_fn_decorator
from pcdet.utils import common_utils
from train_utils.optimization import build_optimizer, build_scheduler
from train_utils.train_utils import train_model


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config for training')

    parser.add_argument('--batch_size', type=int, default=None, required=False, help='batch size for training')
    parser.add_argument('--epochs', type=int, default=None, required=False, help='number of epochs to train for')
    parser.add_argument('--workers', type=int, default=4, help='number of workers for dataloader')
    parser.add_argument('--extra_tag', type=str, default='default', help='extra tag for this experiment')
    parser.add_argument('--ckpt', type=str, default=None, help='checkpoint to start from')
    parser.add_argument('--pretrained_model', type=str, default=None, help='pretrained_model')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm'], default='none')
    parser.add_argument('--tcp_port', type=int, default=18888, help='tcp port for distrbuted training')
    parser.add_argument('--sync_bn', action='store_true', default=False, help='whether to use sync bn')
    parser.add_argument('--fix_random_seed', action='store_true', default=False, help='')
    parser.add_argument('--ckpt_save_interval', type=int, default=1, help='number of training epochs')
    # torch.distributed.launch / torchrun pass --local-rank; OpenPCDet historically used --local_rank
    parser.add_argument('--local-rank', '--local_rank', dest='local_rank', type=int, default=None,
                        help='local rank for distributed training')
    parser.add_argument('--max_ckpt_save_num', type=int, default=30, help='max number of saved checkpoint')
    parser.add_argument('--merge_all_iters_to_one_epoch', action='store_true', default=False, help='')
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER,
                        help='set extra config keys if needed')

    parser.add_argument('--max_waiting_mins', type=int, default=0, help='max waiting minutes')
    parser.add_argument('--start_epoch', type=int, default=0, help='')
    parser.add_argument('--num_epochs_to_eval', type=int, default=0, help='number of checkpoints to be evaluated')
    parser.add_argument(
        '--eval_saved_ckpts_newest_first',
        action='store_true',
        default=False,
        help='After training, evaluate checkpoint_epoch_*.pth from highest epoch to lowest (default: oldest/mtime first)',
    )
    parser.add_argument('--save_to_file', action='store_true', default=False, help='')
    
    parser.add_argument('--use_tqdm_to_record', action='store_true', default=False, help='if True, the intermediate losses will not be logged to file, only tqdm will be used')
    parser.add_argument('--logger_iter_interval', type=int, default=50, help='')
    parser.add_argument('--ckpt_save_time_interval', type=int, default=300, help='in terms of seconds')
    parser.add_argument('--wo_gpu_stat', action='store_true', help='')
    parser.add_argument('--use_amp', action='store_true', help='use mix precision training')

    parser.add_argument('--epoch_frz_swin', type=int, default=None,
                        help='Freeze image_backbone (Swin) for this many epochs; enables TWO_STAGE_FINETUNE when > 0')
    parser.add_argument('--lr_frz_swin', type=float, default=None,
                        help='LR for image_backbone param group after unfreeze (TWO_STAGE_FINETUNE + adam)')
    parser.add_argument('--finetune_lr', '--lr', dest='finetune_lr', type=float, default=None,
                        help='Override OPTIMIZATION.LR for body (non-image_backbone) parameters')

    parser.add_argument(
        '--cosmos_bev_align_train',
        action='store_true',
        default=False,
        help='Enable Cosmos dual-augment BEV spatial alignment (spatial_features_2d) + optional Swin freeze; requires mixed Cosmos loader and --cosmos_bev_align_train on command line.',
    )
    parser.add_argument(
        '--cosmos_bev_align_lambda',
        type=float,
        default=0.1,
        help='Weight for BEV cosine alignment loss when --cosmos_bev_align_train is set.',
    )
    parser.add_argument(
        '--cosmos_bev_align_loss',
        type=str,
        default='infonce',
        choices=['infonce', 'cosine'],
        help='Alignment loss type for Cosmos dual-view BEV alignment.',
    )
    parser.add_argument(
        '--cosmos_bev_align_temp',
        type=float,
        default=0.1,
        help='Temperature for InfoNCE loss (used when --cosmos_bev_align_loss infonce).',
    )
    parser.add_argument(
        '--cosmos_bev_align_skip_swin_freeze',
        action='store_true',
        default=False,
        help='When training with --cosmos_bev_align_train, do NOT freeze Swin (default: freeze Swin for partial finetune).',
    )
    parser.add_argument(
        '--cosmos_bev_align_pair_json',
        type=str,
        default=None,
        help='Optional path to cosmos_single_view_pair_index.json (generation mp4 groups); reserved for RGB-pair training (see docs/COSMOS_BEV_ALIGN_TRAIN.md).',
    )

    args = parser.parse_args()
    # Optional env switch (same semantics as --cosmos_bev_align_train)
    _align_env = os.environ.get('COSMOS_BEV_ALIGN_TRAIN', '').strip().lower()
    if _align_env in ('1', 'true', 'yes', 'on'):
        args.cosmos_bev_align_train = True

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(args.cfg_file.split('/')[1:-1])  # remove 'cfgs' and 'xxxx.yaml'
    
    args.use_amp = args.use_amp or cfg.OPTIMIZATION.get('USE_AMP', False)

    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)

    if args.epoch_frz_swin is not None:
        if 'TWO_STAGE_FINETUNE' not in cfg.OPTIMIZATION:
            cfg.OPTIMIZATION.TWO_STAGE_FINETUNE = EasyDict()
        if args.epoch_frz_swin > 0:
            cfg.OPTIMIZATION.TWO_STAGE_FINETUNE.ENABLED = True
            cfg.OPTIMIZATION.TWO_STAGE_FINETUNE.FREEZE_IMAGE_BACKBONE_EPOCHS = args.epoch_frz_swin
        else:
            cfg.OPTIMIZATION.TWO_STAGE_FINETUNE.ENABLED = False

    if args.lr_frz_swin is not None:
        if 'TWO_STAGE_FINETUNE' not in cfg.OPTIMIZATION:
            cfg.OPTIMIZATION.TWO_STAGE_FINETUNE = EasyDict()
        cfg.OPTIMIZATION.TWO_STAGE_FINETUNE.LR_IMAGE_BACKBONE = args.lr_frz_swin

    if args.finetune_lr is not None:
        cfg.OPTIMIZATION.LR = args.finetune_lr

    if getattr(args, 'cosmos_bev_align_train', False):
        cfg.COSMOS_BEV_ALIGN_TRAIN = True
        cfg.COSMOS_BEV_ALIGN_SKIP_SWIN_FREEZE = bool(getattr(args, 'cosmos_bev_align_skip_swin_freeze', False))
        cfg.COSMOS_BEV_ALIGN_PAIR_JSON = getattr(args, 'cosmos_bev_align_pair_json', None)
        if 'BEV_SPATIAL_ALIGN' not in cfg.MODEL:
            cfg.MODEL.BEV_SPATIAL_ALIGN = EasyDict()
        cfg.MODEL.BEV_SPATIAL_ALIGN.ENABLED = True
        cfg.MODEL.BEV_SPATIAL_ALIGN.LAMBDA = float(args.cosmos_bev_align_lambda)
        cfg.MODEL.BEV_SPATIAL_ALIGN.LOSS_TYPE = str(args.cosmos_bev_align_loss).lower()
        cfg.MODEL.BEV_SPATIAL_ALIGN.TEMPERATURE = float(args.cosmos_bev_align_temp)
        cfg.MODEL.BEV_SPATIAL_ALIGN.PROJ_DIM = 128
    else:
        cfg.COSMOS_BEV_ALIGN_TRAIN = False
        cfg.COSMOS_BEV_ALIGN_SKIP_SWIN_FREEZE = False
        cfg.COSMOS_BEV_ALIGN_PAIR_JSON = None

    return args, cfg


def main():
    args, cfg = parse_config()
    if args.launcher == 'none':
        dist_train = False
        total_gpus = 1
    else:
        if args.local_rank is None:
            args.local_rank = int(os.environ.get('LOCAL_RANK', '0'))
            
        total_gpus, cfg.LOCAL_RANK = getattr(common_utils, 'init_dist_%s' % args.launcher)(
            args.tcp_port, args.local_rank, backend='nccl'
        )
        dist_train = True
        visible_gpus = torch.cuda.device_count()
        if visible_gpus < total_gpus:
            raise RuntimeError(
                'DDP needs one distinct visible GPU per process, but CUDA_VISIBLE_DEVICES only exposes %d device(s) '
                'while world_size=%d (e.g. all ranks map to cuda:0 -> NCCL Duplicate GPU). '
                'Fix: export CUDA_VISIBLE_DEVICES=0,1,... with at least %d IDs before torchrun, or run single-GPU. '
                'Current CUDA_VISIBLE_DEVICES=%s'
                % (visible_gpus, total_gpus, total_gpus, os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)'))
            )

    if args.batch_size is None:
        args.batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    else:
        assert args.batch_size % total_gpus == 0, 'Batch size should match the number of gpus'
        args.batch_size = args.batch_size // total_gpus

    args.epochs = cfg.OPTIMIZATION.NUM_EPOCHS if args.epochs is None else args.epochs

    if args.fix_random_seed:
        common_utils.set_random_seed(666 + cfg.LOCAL_RANK)

    output_dir = cfg.ROOT_DIR / 'output' / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag
    ckpt_dir = output_dir / 'ckpt'
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / ('train_%s.log' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)

    # log to file
    logger.info('**********************Start logging**********************')
    gpu_list = os.environ['CUDA_VISIBLE_DEVICES'] if 'CUDA_VISIBLE_DEVICES' in os.environ.keys() else 'ALL'
    logger.info('CUDA_VISIBLE_DEVICES=%s' % gpu_list)

    if dist_train:
        logger.info('Training in distributed mode : total_batch_size: %d' % (total_gpus * args.batch_size))
    else:
        logger.info('Training with a single process')
        
    for key, val in vars(args).items():
        logger.info('{:16} {}'.format(key, val))
    log_config_to_file(cfg, logger=logger)
    if cfg.LOCAL_RANK == 0:
        os.system('cp %s %s' % (args.cfg_file, output_dir))

    # TensorBoard: enable with USE_TENSORBOARD=1 / true / yes / on (default: disabled)
    _tb_env = os.environ.get('USE_TENSORBOARD', '0').strip().lower()
    _use_tensorboard = _tb_env in ('1', 'true', 'yes', 'on')
    tb_log = (
        SummaryWriter(log_dir=str(output_dir / 'tensorboard'))
        if cfg.LOCAL_RANK == 0 and _use_tensorboard
        else None
    )
    if cfg.LOCAL_RANK == 0:
        if tb_log is not None:
            logger.info('TensorBoard logging: enabled (USE_TENSORBOARD=%r)' % os.environ.get('USE_TENSORBOARD', ''))
        else:
            logger.info(
                'TensorBoard logging: disabled (set USE_TENSORBOARD=1 to enable; current=%r)'
                % os.environ.get('USE_TENSORBOARD', '')
            )

    logger.info("----------- Create dataloader & network & optimizer -----------")
    train_set, train_loader, train_sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_train, workers=args.workers,
        logger=logger,
        training=True,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
        total_epochs=args.epochs,
        seed=666 if args.fix_random_seed else None
    )

    cosmos_train_set = None
    mix_cfg = cfg.get('MIXED_DOMAIN_TRAINING', None)
    if mix_cfg is not None and mix_cfg.get('ENABLED', False):
        cosmos_cfg = copy.deepcopy(cfg.DATA_CONFIG)
        cosmos_cfg.DATA_PATH = mix_cfg.COSMOS_DATA_PATH
        cosmos_cfg.VERSION = ''
        cosmos_cfg.FILTER_MIN_POINTS_IN_GT = False
        # NuScenes CBGS resampling assumes all CLASS_NAMES appear; Cosmos often has empty classes -> ZeroDivisionError.
        cosmos_cfg.BALANCED_RESAMPLING = False
        info_train = mix_cfg.COSMOS_INFO_TRAIN
        if isinstance(info_train, str):
            info_train = [info_train]
        elif info_train is None:
            raise ValueError('MIXED_DOMAIN_TRAINING.COSMOS_INFO_TRAIN must be set when ENABLED')
        cosmos_cfg.INFO_PATH = EasyDict({'train': list(info_train), 'test': list(info_train)})
        if getattr(args, 'cosmos_bev_align_train', False):
            cosmos_cfg.BEV_ALIGN_DUAL_PREPARE = True

        cosmos_train_set, cosmos_loader, _ = build_dataloader(
            dataset_cfg=cosmos_cfg,
            class_names=cfg.CLASS_NAMES,
            batch_size=args.batch_size,
            dist=dist_train,
            workers=args.workers,
            logger=logger,
            training=True,
            merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
            total_epochs=args.epochs,
            seed=666 if args.fix_random_seed else None,
        )
        props = mix_cfg.COSMOS_BATCH_PROPORTION_BY_EPOCH
        props = list(props) if props is not None else [0.0]
        train_loader = MixedDualDomainTrainingWrapper(train_loader, cosmos_loader, props, logger=logger)
        train_loader.nuscenes_dataset = train_set
        train_sampler = None

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=train_set)
    if args.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda()

    if getattr(args, 'cosmos_bev_align_train', False) and not getattr(args, 'cosmos_bev_align_skip_swin_freeze', False):
        from pcdet.utils.cosmos_bev_align_train_utils import apply_cosmos_bev_align_partial_freeze

        apply_cosmos_bev_align_partial_freeze(model, freeze_image_backbone=True, logger=logger)

    optimizer = build_optimizer(model, cfg.OPTIMIZATION)

    # load checkpoint if it is possible
    start_epoch = it = 0
    last_epoch = -1
    if args.pretrained_model is not None:
        model.load_params_from_file(filename=args.pretrained_model, to_cpu=dist_train, logger=logger)

    if args.ckpt is not None:
        it, start_epoch = model.load_params_with_optimizer(args.ckpt, to_cpu=dist_train, optimizer=optimizer, logger=logger)
        last_epoch = start_epoch + 1
    else:
        ckpt_list = glob.glob(str(ckpt_dir / '*.pth'))
              
        if len(ckpt_list) > 0:
            ckpt_list.sort(key=os.path.getmtime)
            while len(ckpt_list) > 0:
                try:
                    it, start_epoch = model.load_params_with_optimizer(
                        ckpt_list[-1], to_cpu=dist_train, optimizer=optimizer, logger=logger
                    )
                    last_epoch = start_epoch + 1
                    break
                except:
                    ckpt_list = ckpt_list[:-1]

    model.train()  # before wrap to DistributedDataParallel to support fixed some parameters
    if dist_train:
        # Use LOCAL_RANK for device id on single-node; avoid % device_count() which maps all ranks to cuda:0 when only one GPU is visible.
        local_rank = int(os.environ.get('LOCAL_RANK', cfg.LOCAL_RANK))
        torch.cuda.set_device(local_rank)
        ts = cfg.OPTIMIZATION.get('TWO_STAGE_FINETUNE', None)
        freeze_swin_epochs = int(ts.get('FREEZE_IMAGE_BACKBONE_EPOCHS', 0)) if ts is not None else 0
        ddp_find_unused = (
            ts is not None and ts.get('ENABLED', False) and freeze_swin_epochs > 0
        ) or bool(getattr(args, 'cosmos_bev_align_train', False))
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=ddp_find_unused
        )
    logger.info(f'----------- Model {cfg.MODEL.NAME} created, param count: {sum([m.numel() for m in model.parameters()])} -----------')
    logger.info(model)

    lr_scheduler, lr_warmup_scheduler = build_scheduler(
        optimizer, total_iters_each_epoch=len(train_loader), total_epochs=args.epochs,
        last_epoch=last_epoch, optim_cfg=cfg.OPTIMIZATION, start_iter=it
    )

    # -----------------------start training---------------------------
    logger.info('**********************Start training %s/%s(%s)**********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    train_model(
        model,
        optimizer,
        train_loader,
        model_func=model_fn_decorator(),
        lr_scheduler=lr_scheduler,
        optim_cfg=cfg.OPTIMIZATION,
        start_epoch=start_epoch,
        total_epochs=args.epochs,
        start_iter=it,
        rank=cfg.LOCAL_RANK,
        tb_log=tb_log,
        ckpt_save_dir=ckpt_dir,
        train_sampler=train_sampler,
        lr_warmup_scheduler=lr_warmup_scheduler,
        ckpt_save_interval=args.ckpt_save_interval,
        max_ckpt_save_num=args.max_ckpt_save_num,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch, 
        logger=logger, 
        logger_iter_interval=args.logger_iter_interval,
        ckpt_save_time_interval=args.ckpt_save_time_interval,
        use_logger_to_record=not args.use_tqdm_to_record, 
        show_gpu_stat=not args.wo_gpu_stat,
        use_amp=args.use_amp,
        cfg=cfg,
    )

    if hasattr(train_set, 'use_shared_memory') and train_set.use_shared_memory:
        train_set.clean_shared_memory()
    if cosmos_train_set is not None and getattr(cosmos_train_set, 'use_shared_memory', False):
        cosmos_train_set.clean_shared_memory()

    logger.info('**********************End training %s/%s(%s)**********************\n\n\n'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    if args.num_epochs_to_eval <= 0:
        logger.info('Skipping post-train evaluation (num_epochs_to_eval=%d). Use test.py or set --num_epochs_to_eval > 0 to evaluate.'
                    % args.num_epochs_to_eval)
    else:
        logger.info('**********************Start evaluation %s/%s(%s)**********************' %
                    (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))
        test_set, test_loader, sampler = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=cfg.CLASS_NAMES,
            batch_size=args.batch_size,
            dist=dist_train, workers=args.workers, logger=logger, training=False
        )
        eval_output_dir = output_dir / 'eval' / 'eval_with_train'
        eval_output_dir.mkdir(parents=True, exist_ok=True)
        args.start_epoch = max(args.epochs - args.num_epochs_to_eval, 0)  # Only evaluate the last args.num_epochs_to_eval epochs

        repeat_eval_ckpt(
            model.module if dist_train else model,
            test_loader, args, eval_output_dir, logger, ckpt_dir,
            dist_test=dist_train,
            exit_when_no_pending_ckpt=True,
        )
        logger.info('**********************End evaluation %s/%s(%s)**********************' %
                    (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))


if __name__ == '__main__':
    main()
