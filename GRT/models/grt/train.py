"""Train radar model."""

import json
import os
import re
import time
from argparse import ArgumentParser

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.strategies import DDPStrategy

from deepradar import DeepRadar, config


def _parse():
    p = ArgumentParser(description="Train radar model.")

    g = p.add_argument_group("Path")
    g.add_argument("-p", "--path", default="data", help="Root dataset directory.")
    g.add_argument("-o", "--out", default="results", help="Root results directory.")

    g = p.add_argument_group("Training")
    g.add_argument(
        "-c", "--cfg", nargs="+", default=None,
        help="Training configuration; see `deepradar.config` for parsing rules. "
        "Must be specified unless resuming with `--checkpoint <checkpoint>`.")
    g.add_argument(
        "--cfg_dir", default="config", help="Configuration base directory.")
    g.add_argument(
        "-k", "--checkpoint", default=None,
        help="Checkpoint to load, if specified. Should have the structure "
        "`<folder>/checkpoints/<checkpoint>.ckpt`, where `folder` contains "
        "a `hparams.yaml` file.")
    g.add_argument(
        "--epochs", default=-1, type=int, help="Maximum number of epochs.")
    g.add_argument(
        "--max_steps", default=-1, type=int,
        help="Maximum number of training steps (-1 disables).")
    g.add_argument(
        "--seed", default=None, type=int,
        help="Global random seed for reproducible experiments.")
    g.add_argument(
        "--metric", default="loss/val",
        help="Metric to watch for convergence (e.g. `loss/val`).")
    g.add_argument(
        "--patience", default=3, type=int,
        help="Stop after this many validation checks with no improvement.")
    g.add_argument(
        "--find_unused", default=False, action="store_true",
        help="Find unused parameters during training; only necessary for some "
        "models with some underlying library bugs.")

    g = p.add_argument_group("Fine tuning")
    g.add_argument(
        "-b", "--base_model", default=None,
        help="Base model to load, if specified. Should be a experiment "
        "directory containing a `hparams.yaml` file and `checkpoints` "
        "directory, or a `weights.pth` file.")
    g.add_argument(
        "--base_checkpoint", default=None,
        help="Checkpoint filename inside --base_model/checkpoints.")
    g.add_argument(
        "-d", "--load_decoder", default=False, action="store_true",
        help="Load decoder weights (skipping `unpatch.*`) as well.")
    g.add_argument(
        "--load_full_decoder", default=False, action="store_true",
        help="Load decoder weights (including unpatch.*).")
    g.add_argument(
        "-f", "--freeze", action="store_true", default=False,
        help="Freeze encoder (i.e. don't allow tuning the encoder).")
    g.add_argument(
        "--skip_encoder_load", action="store_true", default=False,
        help="When --base_model is set, skip loading encoder weights.")
    g.add_argument(
        "--load_lidar_from_base", action="store_true", default=False,
        help="For FusionEncoder: load lidar_enc weights from --base_model.")
    g.add_argument(
        "--freeze_lidar", action="store_true", default=False,
        help="For FusionEncoder: freeze lidar_enc after loading base weights.")

    g = p.add_argument_group("Logging")
    g.add_argument(
        "-n", "--name", default=None,
        help="Method name (for experiment tracking only).")
    g.add_argument(
        "-v", "--version", default=None,
        help="Experiment version (for experiment tracking only).")
    g.add_argument(
        "--val_interval", default=0.5, type=float,
        help="Validation interval, as a fraction of each epoch.")
    g.add_argument(
        "--log_example_interval", default=500, type=int,
        help="Interval to log example train images.")
    g.add_argument(
        "--log_interval", default=100, type=int,
        help="Logging interval for training statistics.")
    g.add_argument(
        "--num_checkpoints", default=-1, type=int,
        help="Number of checkpoints to save.")

    g = p.add_argument_group("Environment")
    g.add_argument(
        "-e", "--environment", default="local",
        help="Current system environment. Known options: local (generic system "
        "with possibly multiple GPUs), psc (bridges-2 @ PSC).")
    g.add_argument(
        "--workers", default=None, type=int,
        help="Number of dataloader workers. By default, the dataloader will "
        "use the number of (virtual) cores in the system.")

    return p


def _remap_nrdk_layer_key(key: str) -> str:
    """Map NRDK TransformerEncoder layer keys to deepradar TransformerLayer."""
    key = re.sub(r"\.self_attn\.", ".attn.", key)
    key = re.sub(r"\.norm1\.", ".norm.", key)
    key = re.sub(r"\.norm2\.", ".feedforward.0.", key)
    key = re.sub(r"\.linear1\.", ".feedforward.1.", key)
    key = re.sub(r"\.linear2\.", ".feedforward.4.", key)
    return key


def _normalize_base_state(state_dict: dict) -> dict:
    """Map NRDK/Lightning checkpoint keys to DeepRadar module keys."""
    out: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        k = key
        if k.startswith("model."):
            k = k[len("model."):]
        k = k.replace("tokenizer.patch", "patch")
        k = k.replace("tokenizer.readout", "readout")
        k = k.replace("patch.linear.", "patch.reduction.")
        if k.startswith("encoder."):
            k = "encoder." + _remap_nrdk_layer_key(k[len("encoder."):])
        out[k] = value
    return out


def _load_base_state(args) -> dict:
    if args.base_model.endswith(".pth"):
        weights = torch.load(args.base_model, map_location="cpu")
        if isinstance(weights, dict) and "state_dict" in weights:
            weights = weights["state_dict"]
        return _normalize_base_state(weights)

    checkpoint_name = args.base_checkpoint
    if checkpoint_name is None:
        checkpoint_dir = os.path.join(args.base_model, "checkpoints")
        checkpoints = sorted([
            c for c in os.listdir(checkpoint_dir) if c.endswith(".ckpt")
        ])
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}.")
        checkpoint_name = checkpoints[-1]

    weights_path = os.path.join(
        args.base_model, "weights.pth")
    if os.path.isfile(weights_path):
        weights = torch.load(weights_path, map_location="cpu")
        return _normalize_base_state(weights)

    checkpoint_path = os.path.join(
        args.base_model, "checkpoints", checkpoint_name)
    base_ckpt = torch.load(checkpoint_path, map_location="cpu")
    base_state = base_ckpt.get("state_dict", base_ckpt)
    return _normalize_base_state(base_state)


def _select_matching(module, prefix: str, base_state: dict) -> tuple[dict, int]:
    target = module.state_dict()
    params = {
        k[len(prefix):]: v
        for k, v in base_state.items()
        if k.startswith(prefix) and k[len(prefix):] in target
    }
    return params, len(target)


def _load_encoder_from_base(model, base_state: dict, label: str) -> tuple[int, int]:
    if label == "encoder":
        module = model.encoder
        prefix = "encoder."
    else:
        module = getattr(model.encoder, label, None)
        if module is None:
            return 0, 0
        prefix = f"{label}."

    target = module.state_dict()
    encoder_params = {
        k[len(prefix):]: v
        for k, v in base_state.items()
        if k.startswith(prefix) and k[len(prefix):] in target
    }
    if label == "encoder":
        for top_key in ("patch.", "readout."):
            for k, v in base_state.items():
                if k.startswith(top_key):
                    sub = k[len(top_key):]
                    full = f"{top_key}{sub}"
                    if full in target and v.shape == target[full].shape:
                        encoder_params[full] = v
    if not encoder_params and label == "radar_enc":
        # Occupancy checkpoints use flat encoder.* keys.
        encoder_params = {
            k[len("encoder."):]: v
            for k, v in base_state.items()
            if k.startswith("encoder.") and k[len("encoder."): ] in target
        }
    encoder_total = len(target)
    incompatible = module.load_state_dict(encoder_params, strict=False)
    loaded = len(encoder_params)
    print(
        f"[base_model] {label}: loaded {loaded}/{encoder_total} "
        f"params from base (missing={len(incompatible.missing_keys)}, "
        f"unexpected={len(incompatible.unexpected_keys)}).")
    return loaded, encoder_total


def _maybe_freeze(module, loaded: int, total: int, label: str) -> None:
    if loaded >= total and total > 0:
        module.eval()
        for param in module.parameters():
            param.requires_grad = False
        print(f"[base_model] {label} frozen (full pretrained load).")
    elif loaded > 0:
        print(
            f"[base_model] WARNING: {label} not fully restored from base "
            f"({loaded}/{total} params); skipping freeze.")


def _main(args):
    if args.seed is not None:
        L.seed_everything(args.seed, workers=True)

    if args.environment == "psc":
        torch.multiprocessing.set_sharing_strategy("file_system")

    if args.cfg is None:
        if args.checkpoint is not None:
            experiment_dir = os.path.dirname(os.path.dirname(args.checkpoint))
            args.cfg = [os.path.join(experiment_dir, "hparams.yaml")]
        else:
            print("Must specify a `config.yaml` file if not resuming training.")
            raise SystemExit(1)
    else:
        args.cfg = [os.path.join(args.cfg_dir, c) for c in args.cfg]

    model_cfg = config.load_config(*args.cfg)
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        model = DeepRadar(**model_cfg)
    else:
        # Resume via trainer.fit(ckpt_path=...); build architecture from -c configs.
        model = DeepRadar(**model_cfg)

    if args.base_model is not None and args.checkpoint is None:
        base_state = _load_base_state(args)

        if not args.skip_encoder_load:
            radar_enc = getattr(model.encoder, "radar_enc", None)
            lidar_enc = getattr(model.encoder, "lidar_enc", None)
            if radar_enc is not None and not args.load_lidar_from_base:
                loaded, total = _load_encoder_from_base(model, base_state, "radar_enc")
                if args.freeze:
                    _maybe_freeze(radar_enc, loaded, total, "radar_enc")
            else:
                loaded, total = _load_encoder_from_base(model, base_state, "encoder")
                if args.freeze:
                    _maybe_freeze(model.encoder, loaded, total, "encoder")

            if args.load_lidar_from_base and lidar_enc is not None:
                loaded, total = _load_encoder_from_base(model, base_state, "lidar_enc")
                if args.freeze_lidar:
                    _maybe_freeze(lidar_enc, loaded, total, "lidar_enc")

        if args.load_decoder or args.load_full_decoder:
            decoder_params, decoder_total = _select_matching(
                model.decoder, "decoder.", base_state)
            if args.load_decoder and not args.load_full_decoder:
                decoder_params = {
                    k: v for k, v in decoder_params.items()
                    if not k.startswith("unpatch")}
            model.decoder.load_state_dict(decoder_params, strict=False)
            print(
                f"[base_model] decoder: loaded {len(decoder_params)}/"
                f"{decoder_total} params from base.")

    model.configure(log_interval=args.log_interval)
    data = model.get_dataset(args.path, n_workers=args.workers)

    checkpoint = ModelCheckpoint(
        monitor=args.metric, save_top_k=args.num_checkpoints,
        save_last=True, dirpath=None)
    stopping = EarlyStopping(
        monitor=args.metric, min_delta=0.0, patience=args.patience, mode="min")
    logger = TensorBoardLogger(
        args.out, name=args.name, version=args.version,
        default_hp_metric=False)
    strategy = DDPStrategy(find_unused_parameters=args.find_unused)

    max_steps = args.max_steps if args.max_steps > 0 else -1
    max_epochs = args.epochs if args.epochs > 0 else -1
    trainer = L.Trainer(
        logger=logger,
        log_every_n_steps=args.log_interval,
        callbacks=[checkpoint, stopping],
        max_steps=max_steps,
        max_epochs=max_epochs,
        val_check_interval=args.val_interval,
        strategy=strategy,
        precision="16-mixed")

    start = time.perf_counter()
    trainer.fit(model=model, datamodule=data, ckpt_path=ckpt_path)
    duration = time.perf_counter() - start

    def _ckpt_step(path: str) -> int | None:
        if not path:
            return None
        base = os.path.basename(path)
        marker = "step="
        if marker not in base:
            return None
        return int(base.split(marker, 1)[1].split(".ckpt", 1)[0])

    best_path = checkpoint.best_model_path or ""
    last_path = checkpoint.last_model_path or ""
    steps_per_epoch = None
    try:
        steps_per_epoch = int(trainer.num_training_batches)
    except (TypeError, ValueError, AttributeError):
        pass
    batch_size = getattr(data, "batch_size", None)

    with open(os.path.join(logger.log_dir, "meta.json"), "w") as f:
        json.dump({
            "best": os.path.basename(best_path) if best_path else "none",
            "last": os.path.basename(last_path) if last_path else "none",
            "duration": duration,
            "max_steps": max_steps if max_steps > 0 else None,
            "global_step": int(trainer.global_step),
            "steps_per_epoch": steps_per_epoch,
            "batch_size": batch_size,
            "best_step": _ckpt_step(best_path),
            "last_step": _ckpt_step(last_path),
        }, f)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    _main(_parse().parse_args())
