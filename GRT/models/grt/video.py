"""Render comparison video."""

import argparse
import json
import os
from dataclasses import dataclass

import imageio
import numpy as np
import yaml
from beartype.typing import Any, Callable, Iterator, cast
from einops import rearrange
from jax import numpy as jnp
from jaxtyping import Array, UInt
from roverd import Dataset, sensors
from tqdm import tqdm

from roverp import graphics

from video_compat import (
    CFARProcessing as CompatCFARProcessing,
    cfar_points,
    doppler_range_azimuth_elevation,
)

try:
    from roverp import CFARProcessing, doppler_range_azimuth_elevation as roverp_drae
except (ImportError, AttributeError):
    CFARProcessing = CompatCFARProcessing
    roverp_drae = None


GRID_LAYOUT: dict[tuple[int, int, int, int], str] = {
    (0, 640, 1280, 3840): "radar",
    (640, 1280, 0, 1280): "cfar2",
    (1280, 1920, 0, 1280): "bev",
    (1920, 2560, 0, 1280): "bev_gt",
    (640, 1280, 1280, 2560): "cfar3",
    (1280, 1920, 1280, 2560): "base",
    (1920, 2560, 1280, 2560): "lidar",
    (640, 1280, 2560, 3840): "camera",
    (1280, 1920, 2560, 3840): "seg",
    (1920, 2560, 2560, 3840): "seg_gt",
}

@dataclass
class ChannelSpec:
    """Config for a model-backed stream channel."""

    name: str
    model_dir: str
    key: str
    adapter: Callable[[Any], np.ndarray] | None = None


def _polar_to_bev_numpy(polar: np.ndarray, height: int = 256) -> np.ndarray:
    """Convert 2D front-view polar image to cartesian BEV."""
    data = np.asarray(polar)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D polar image, got shape={data.shape}.")

    rmax = data.shape[1] - 1
    thetamax = data.shape[0] - 1

    x, y = np.meshgrid(
        np.linspace(-rmax, rmax, height * 2, dtype=np.float32),
        np.linspace(0, rmax, height, dtype=np.float32),
        indexing="xy")
    r = np.sqrt(x**2 + y**2)
    theta = np.arccos(np.clip(x / np.maximum(r, 1e-6), -1.0, 1.0))

    ir = np.floor(r).astype(np.int32)
    itheta = np.floor(theta / np.pi * thetamax).astype(np.int32)

    mask = ir > rmax
    ir[mask] = 0
    itheta = np.clip(itheta, 0, thetamax)

    bev = data[itheta, ir]
    bev = np.array(bev, copy=True)
    bev[mask] = 0
    return bev


def _adapt_seg_frame(x: Any) -> np.ndarray:
    """Normalize segmentation frame shape for rendering."""
    arr = np.asarray(x)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def _adapt_bev_frame(x: Any) -> np.ndarray:
    """Normalize BEV frame shape for rendering.

    Supports:
    - legacy cartesian BEV: `[H, W]`
    - NRDK occupancy2d render: `[1, azimuth, range]` (polar)
    """
    arr = np.asarray(x)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = _polar_to_bev_numpy(arr[0], height=256)
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr


def _adapt_occ3d_depth_frame(x: Any) -> np.ndarray:
    """Convert 3D occupancy render to a 2D depth-like map."""
    arr = np.asarray(x)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        return arr

    occ = arr > 0
    has = np.any(occ, axis=-1)
    depth = np.argmax(occ, axis=-1).astype(np.float32)
    depth[~has] = 0.0
    if arr.shape[-1] > 1:
        depth = depth / float(arr.shape[-1] - 1) * 255.0
    return depth.astype(np.uint8)


def _adapt_lidar_bev_frame(x: Any, height: int = 256) -> np.ndarray:
    """Approximate lidar front BEV from range image."""
    rng = np.asarray(x).astype(np.float32)
    if rng.ndim != 2:
        return np.zeros((height, height * 2), dtype=np.uint8)

    h, w = rng.shape
    theta = np.linspace(-np.pi, np.pi, w, endpoint=False, dtype=np.float32)
    r = np.clip(rng, 0.0, 65535.0)

    xcoord = r * np.cos(theta)[None, :]
    ycoord = r * np.sin(theta)[None, :]
    valid = (r > 0.0) & (r < 65535.0) & (xcoord > 0.0)
    if not np.any(valid):
        return np.zeros((height, height * 2), dtype=np.uint8)

    front_max = float(np.percentile(xcoord[valid], 99.0))
    front_max = max(front_max, 1.0)

    ix = np.clip((xcoord / front_max * (height - 1)).astype(np.int32), 0, height - 1)
    iy = np.clip(
        (((ycoord / front_max) + 1.0) * 0.5 * (height * 2 - 1)).astype(np.int32),
        0, height * 2 - 1)

    acc = np.zeros((height, height * 2), dtype=np.float32)
    np.add.at(acc, (ix[valid], iy[valid]), 1.0)
    acc = np.log1p(acc)
    if acc.max() > 0:
        acc = acc / acc.max()
    bev = (acc * 255.0).astype(np.uint8)
    # Force horizontal flip to match the expected BEV orientation.
    return np.fliplr(bev)


def _iter_mapped(
    stream: Iterator[Any], adapter: Callable[[Any], np.ndarray] | None
) -> Iterator[np.ndarray]:
    """Map stream frames through an optional adapter."""
    if adapter is None:
        for x in stream:
            yield np.asarray(x)
    else:
        for x in stream:
            yield adapter(x)


def _write_debug_tiles(
    frame: np.ndarray, out_dir: str, channel_sources: dict[str, str]
) -> None:
    """Write full frame and per-tile debug images."""
    os.makedirs(out_dir, exist_ok=True)
    imageio.imwrite(os.path.join(out_dir, "frame_full.png"), frame)

    for box, name in GRID_LAYOUT.items():
        x0, x1, y0, y1 = box
        tile = frame[x0:x1, y0:y1]
        imageio.imwrite(os.path.join(out_dir, f"tile_{name}.png"), tile)

    with open(os.path.join(out_dir, "channel_sources.json"), "w") as f:
        json.dump(channel_sources, f, indent=2, sort_keys=True)


def _parse(p):
    p.add_argument("-p", "--path", help="Dataset path (trace name).")
    p.add_argument(
        "-o", "--out", default=None, help="Output path.")
    p.add_argument("-d", "--data", default="data", help="Path to datasets.")
    p.add_argument(
        "-r", "--results", default="results", help="Path to results.")
    p.add_argument(
        "--font", default=None, help="Use a specific `.ttf` font file.")
    p.add_argument(
        "-f", "--fps", type=float, default=30.0,
        help="Output video framerate.")
    p.add_argument(
        "-s", "--timescale", type=float, default=1.0,
        help="Real time to video time scale factor (larger = faster)")
    p.add_argument(
        "--anon", default=False, action='store_true',
        help="Anonymize trace name (keeping root, but hiding place name).")
    p.add_argument(
        "--duration", type=float,
        help="Stop early after `--duration` seconds.")
    p.add_argument(
        "--base-dir", default="history/t4x1_base_small",
        help="Results subdir for depth predictions (under --results).")
    p.add_argument(
        "--base-key", default="occ3d",
        help="Channel key for base prediction (`depth`, `occ3d`, or `auto`).")
    p.add_argument(
        "--seg-dir", default="history/t4x1_semseg_small",
        help="Results subdir for seg (default: {base-dir}.seg).")
    p.add_argument(
        "--bev-dir", default="history/t4x1_occ2d_small",
        help="Results subdir for bev (default: {base-dir}.bev).")
    p.add_argument(
        "--minimal", action="store_true",
        help="Only render radar/lidar/camera/base (skip seg/bev/gt/cfar).")
    p.add_argument(
        "--seg-key", default="semseg",
        help="Channel name for segmentation predictions.")
    p.add_argument(
        "--seg-gt-source", default="dataset", choices=["dataset", "results"],
        help="Source of segmentation GT channel.")
    p.add_argument(
        "--seg-gt-key", default="seg_gt",
        help="Channel name for segmentation ground truth.")
    p.add_argument(
        "--seg-gt-dataset-key", default="segment",
        help="Dataset camera channel key for segmentation GT.")
    p.add_argument(
        "--bev-key", default="bev",
        help="Channel name for BEV predictions.")
    p.add_argument(
        "--bev-gt-key", default="bev_gt",
        help="Channel name for BEV ground truth.")
    p.add_argument(
        "--allow-missing", action="store_true",
        help="Allow missing non-minimal grid channels (renders partial grid).")
    p.add_argument(
        "--gt-policy", default="placeholder", choices=["strict", "placeholder"],
        help="How to handle missing GT channels in full grid.")
    p.add_argument(
        "--radar-mode", default="compat", choices=["auto", "legacy", "compat"],
        help="Radar front-view transform backend.")
    p.add_argument(
        "--cfar-mode", default="compat", choices=["auto", "legacy", "compat"],
        help="CFAR transform backend.")
    p.add_argument(
        "--cfar-max-points", type=int, default=256,
        help="Maximum CFAR points for compat mode.")
    p.add_argument(
        "--cfar-threshold", type=float, default=0.001,
        help="CFAR threshold for compat mode.")
    p.add_argument(
        "--cfar-radius", type=float, default=6.2,
        help="Point radius used in CFAR scatter plots.")
    p.add_argument(
        "--cfar-min-intensity", type=float, default=0.08,
        help="Lower intensity floor to keep sparse CFAR points visible.")
    p.add_argument(
        "--debug-dir", default=None,
        help="If set, write first-frame debug tiles and source map.")


def _eval_sensor(results: str, model_dir: str, trace: str, channel: str):
    path = os.path.join(results, model_dir, "eval", trace)
    if not os.path.isdir(path):
        return None
    try:
        return iter(sensors.SensorData(path)[channel].read())
    except (KeyError, ValueError, FileNotFoundError):
        return None


def _load(args):
    """Load timestamps and streams."""
    ds = Dataset(os.path.join(args.data, args.path))

    base_dir = args.base_dir
    seg_dir = args.seg_dir or (base_dir + ".seg")
    bev_dir = args.bev_dir or (base_dir + ".bev")

    align = np.load(os.path.join(
        args.data, args.path, "_fusion", "indices.npz"))
    ts_model = ds[align["sensors"][0]].timestamps()[align["indices"][:, 0]]

    streams = {
        "lidar": cast(
            sensors.LidarData, ds["lidar"]).destaggered_stream("rng"),
        "camera": ds["camera"]["video.avi"].stream_prefetch(),
        "radar": cast(
            sensors.RadarData, ds["radar"]).iq_stream(prefetch=True, batch=0),
    }
    timestamps = {
        "radar": ds["radar"].timestamps(),
        "camera": ds["camera"].timestamps(),
        "lidar": ds["lidar"].timestamps(),
    }
    channel_sources = {
        "radar": "dataset:radar/iq",
        "lidar": "dataset:lidar/rng",
        "camera": "dataset:camera/video.avi",
    }

    def _register(spec: ChannelSpec) -> bool:
        stream = _eval_sensor(args.results, spec.model_dir, args.path, spec.key)
        if stream is None:
            return False
        streams[spec.name] = _iter_mapped(stream, spec.adapter)
        timestamps[spec.name] = ts_model
        channel_sources[spec.name] = (
            f"results:{spec.model_dir}/eval/{args.path}:{spec.key}")
        return True

    base_keys = (
        ["depth", "occ3d"] if args.base_key == "auto" else [args.base_key])
    for key in base_keys:
        if _register(ChannelSpec(
            "base", base_dir, key,
            adapter=_adapt_occ3d_depth_frame if key == "occ3d" else None)):
            break

    specs = [
        ChannelSpec("seg", seg_dir, args.seg_key, adapter=_adapt_seg_frame),
        ChannelSpec("bev", bev_dir, args.bev_key, adapter=_adapt_bev_frame),
    ]
    for spec in specs:
        _register(spec)

    if not args.minimal:
        gt_specs = [
            ChannelSpec(
                "bev_gt", bev_dir, args.bev_gt_key, adapter=_adapt_bev_frame),
        ]
        for spec in gt_specs:
            _register(spec)

        if args.seg_gt_source == "dataset":
            try:
                seg_channel = ds["camera"][args.seg_gt_dataset_key]
                streams["seg_gt"] = _iter_mapped(
                    iter(seg_channel.read()), _adapt_seg_frame)
                if hasattr(seg_channel, "timestamps"):
                    timestamps["seg_gt"] = seg_channel.timestamps()
                else:
                    timestamps["seg_gt"] = timestamps["camera"]
                channel_sources["seg_gt"] = (
                    f"dataset:camera/{args.seg_gt_dataset_key}")
            except (KeyError, FileNotFoundError, ValueError):
                pass
        else:
            _register(ChannelSpec(
                "seg_gt", seg_dir, args.seg_gt_key, adapter=_adapt_seg_frame))

        if "bev_gt" not in streams:
            streams["bev_gt"] = _iter_mapped(
                cast(sensors.LidarData, ds["lidar"]).destaggered_stream("rng"),
                _adapt_lidar_bev_frame)
            timestamps["bev_gt"] = timestamps["lidar"]
            channel_sources["bev_gt"] = "derived:lidar/rng->bev"

    return timestamps, streams, channel_sources


def _renderer(
    args, active_channels: set[str], placeholder_channels: set[str]
):
    """Create (and close on) renderer."""
    viridis = graphics.mpl_colormap('viridis')
    inferno = graphics.mpl_colormap('inferno')

    with open("schema/colors.yaml") as f:
        colors = np.array(yaml.load(f, Loader=yaml.SafeLoader)["colors"])

    def _resolve_mode(name: str, requested: str, has_legacy: bool) -> str:
        if requested == "legacy":
            if not has_legacy:
                raise ValueError(
                    f"{name} mode is 'legacy' but legacy API is unavailable.")
            return "legacy"
        if requested == "compat":
            return "compat"
        return "legacy" if has_legacy else "compat"

    radar_mode = _resolve_mode(
        "radar", args.radar_mode, roverp_drae is not None)
    cfar_mode = _resolve_mode(
        "cfar", args.cfar_mode, CFARProcessing is not None)

    def radar_tf(iq):
        # doppler-tx-rx-range
        if radar_mode == "legacy":
            drae = roverp_drae(iq)[:, ::-1, :, :]  # type: ignore[arg-type]
        else:
            drae = doppler_range_azimuth_elevation(iq)[:, ::-1, :, :]
        concat = rearrange(drae, "d r a e -> (e r) (a d)")
        return graphics.render_image(
            concat, viridis, resize=(640, 2560), pmin=1.0, pmax=99.9)

    def lidar_tf(x):
        return graphics.render_image(
            x[:, 512:-512], colors=viridis, resize=(640, 1280),
            scale=11000 if args.path.startswith("indoor") else 22000)

    def camera_tf(img):
        crop = img[60:-60]
        return graphics.resize(crop, height=640, width=1280)

    def depth_tf(y: UInt[Array, "h w"]):
        depth = jnp.asarray(y, dtype=jnp.float32)
        # Use robust percentile stretching so low-range depth maps remain visible.
        lo, hi = jnp.percentile(depth, jnp.array([2.0, 99.5]))
        hi = jnp.maximum(hi, lo + 1e-3)
        depth = (jnp.clip(depth, lo, hi) - lo) / (hi - lo)
        return graphics.render_image(
            depth, colors=viridis, resize=(640, 1280), scale=1.0)

    def bev_tf(y):
        y = jnp.asarray(y)
        y = y[::-1, ::-1]
        return graphics.render_image(y, colors=inferno, resize=(640, 1280))

    def seg_tf(y):
        return graphics.resize(
            jnp.take(colors, y, axis=0), height=640, width=1280)

    proc_cfar = None
    if cfar_mode == "legacy":
        ds = Dataset(os.path.join(args.data, args.path))
        sensor = cast(sensors.RadarData, ds["radar"])
        sample = sensor.iiqq16_to_iq64(sensor['iq'].read(samples=1024))
        proc_cfar = CFARProcessing(  # type: ignore[misc]
            jnp.array(sample), max_points=256, cfar_threshold=0.001)

    def cfar_tf2d(iq):
        if cfar_mode == "legacy":
            rng, az, _, intensity = proc_cfar(iq[None, ...])  # type: ignore[operator]
            x = jnp.sin(az[0]) * rng[0]
            y = jnp.cos(az[0]) * rng[0]
            intensity = intensity[0]
        else:
            rng, az, _, intensity = cfar_points(
                iq, max_points=args.cfar_max_points,
                threshold=args.cfar_threshold)
            x = jnp.sin(jnp.asarray(az)) * jnp.asarray(rng)
            y = jnp.cos(jnp.asarray(az)) * jnp.asarray(rng)

        left, right = jnp.percentile(intensity, jnp.array([5, 98]))
        intensity = (jnp.clip(intensity, left, right) - left) / (right - left + 1e-6)
        intensity = intensity**0.5
        intensity = jnp.maximum(intensity, args.cfar_min_intensity)
        scattered = graphics.Scatter(radius=args.cfar_radius, resolution=(640, 1280))(
            x / 512 + 0.5, y / 256, intensity)
        return graphics.render_image(scattered, colors=inferno)

    def cfar_tf3d(iq):
        if cfar_mode == "legacy":
            rng, az, el, _ = proc_cfar(iq[None, ...])  # type: ignore[operator]
            rng, az, el = rng[0], az[0], el[0]
        else:
            rng, az, el, _ = cfar_points(
                iq, max_points=args.cfar_max_points,
                threshold=args.cfar_threshold)
        # Normalize az/el to [0, 1] to avoid edge clipping artifacts.
        az01 = jnp.clip(jnp.asarray(az) / np.pi + 0.5, 0.0, 1.0)
        el01 = jnp.clip(jnp.asarray(el) / (np.pi / 2) + 0.5, 0.0, 1.0)
        scattered = graphics.Scatter(radius=args.cfar_radius, resolution=(640, 1280))(
            az01, el01, jnp.asarray(rng) / 256)
        return graphics.render_image(scattered, colors=viridis)

    def _placeholder_tf(color: tuple[int, int, int]):
        base = jnp.array([20, 20, 20], dtype=jnp.uint8)
        accent = jnp.array(color, dtype=jnp.uint8)

        def _tf(_x):
            yy, xx = jnp.indices((640, 1280))
            stripes = ((xx // 32 + yy // 32) % 2).astype(jnp.uint8)
            frame = jnp.ones((640, 1280, 3), dtype=jnp.uint8) * base
            frame = frame + stripes[..., None] * accent
            return jnp.clip(frame, 0, 255).astype(jnp.uint8)

        return _tf

    transforms = {
        "lidar": lidar_tf,
        "camera": camera_tf,
        "radar": radar_tf,
        "base": depth_tf,
        "seg": seg_tf,
        "seg_gt": seg_tf,
        "bev": bev_tf,
        "bev_gt": bev_tf,
        "cfar2": cfar_tf2d,
        "cfar3": cfar_tf3d,
    }
    if "seg_gt" in placeholder_channels:
        transforms["seg_gt"] = _placeholder_tf((120, 40, 0))
    if "bev_gt" in placeholder_channels:
        transforms["bev_gt"] = _placeholder_tf((0, 30, 120))

    channels = {
        box: name for box, name in GRID_LAYOUT.items() if name in active_channels}
    channel_tf = {k: transforms[k] for k in active_channels}
    seg_gt_title = "Seg GT" + (" (derived)" if "seg_gt" in placeholder_channels else "")
    bev_gt_title = "Lidar BEV" + (" (derived)" if "bev_gt" in placeholder_channels else "")

    return graphics.Render(
        size=(2560, 3840),
        channels=channels,
        transforms=channel_tf,
        text={
            (20, 40): "GRT Small IQ-1M",
            (100, 40): (
                (args.path.split("/")[0] + "/<anonymous.location>")
                if args.anon else args.path),
            (180, 40): "+{mm:02d}:{ss:05.2f}s",
            (260, 40): "radar   {radar:06d}",
            (340, 40): "lidar   {lidar:06d}",
            (420, 40): "camera  {camera:06d}",
            (20, 1280 + 40): "Radar Front View",
            (640 + 40, 40): "Radar BEV (CFAR)",
            (1280 + 40, 40): "Radar BEV Pred",
            (1920 + 40, 40): bev_gt_title,
            (640 + 40, 1280 + 40): "Radar Front (CFAR 3D)",
            (1280 + 40, 1280 + 40): "Radar Depth Pred",
            (1920 + 40, 1280 + 40): "Lidar Front View",
            (640 + 40, 2560 + 40): "Camera View",
            (1280 + 40, 2560 + 40): "Radar Seg Pred",
            (1920 + 40, 2560 + 40): seg_gt_title,
        },
        font=graphics.JaxFont(args.font, size=60),
        textcolor=(255, 255, 255)
    )


def _main(args):

    if args.out is None:
        args.out = "compare.mp4"

    timestamps, streams, channel_sources = _load(args)
    if "base" not in streams:
        raise ValueError(
            "No depth predictions found. Run evaluate.py --render first.")
    active = set(streams.keys())
    duplicates: dict[str, str] = {}
    placeholder_channels: set[str] = set()
    if args.minimal:
        active &= {"radar", "lidar", "camera", "base"}
    else:
        active |= {"cfar2", "cfar3"}
        duplicates.update({"cfar2": "radar", "cfar3": "radar"})

        required_core = {
            "radar", "cfar2", "cfar3",
            "bev", "base", "lidar", "camera", "seg"
        }
        missing_core = sorted(required_core - active)
        if missing_core and not args.allow_missing:
            raise ValueError(
                "Missing channels for full grid core: "
                + ", ".join(missing_core)
                + ". Provide correct --base-dir/--seg-dir/--bev-dir and "
                "channel keys (--seg-key/--seg-gt-key/--bev-key/--bev-gt-key), "
                "or pass --allow-missing to render partial grid.")

        for gt, ref in [("seg_gt", "seg"), ("bev_gt", "bev")]:
            if gt in active:
                continue
            if args.gt_policy == "placeholder" and ref in active:
                active.add(gt)
                duplicates[gt] = ref
                placeholder_channels.add(gt)
                channel_sources[gt] = f"placeholder:{ref}"

        missing_gt = sorted({"seg_gt", "bev_gt"} - active)
        if missing_gt and not args.allow_missing:
            raise ValueError(
                "Missing GT channels for full grid: "
                + ", ".join(missing_gt)
                + f". Current gt policy is '{args.gt_policy}'.")

    if "cfar2" in active:
        channel_sources.setdefault("cfar2", "derived:cfar2(radar)")
    if "cfar3" in active:
        channel_sources.setdefault("cfar3", "derived:cfar3(radar)")

    render_func = _renderer(args, active, placeholder_channels)
    frame_time = 1 / args.fps * args.timescale

    est_n_frames = int((
        min(v[-1] for v in timestamps.values())
        - max(v[0] for v in timestamps.values())
    ) / frame_time) // 32

    synced = graphics.synchronize(
        streams, timestamps, period=frame_time, round=1.0,
        duplicate=duplicates, batch=32,
        stop_at=0.0 if args.duration is None else args.duration)

    def _stack(batch):
        stacks = {
            k: jnp.stack([frameset[k] for _, _, frameset in batch])
            for k in batch[0][2]}
        captions = [
            {"mm": int(t / 60), "ss": (t % 60), **ii} for t, ii, _ in batch]
        return stacks, captions

    writer = imageio.get_writer(
        args.out, fps=args.fps, format="FFMPEG", codec="libx264")
    debug_written = False
    try:
        for batch in tqdm(synced, total=est_n_frames):
            frames = np.asarray(render_func(*_stack(batch)))
            if args.debug_dir is not None and not debug_written:
                frame0 = frames[0] if frames.ndim == 4 else frames
                _write_debug_tiles(
                    frame0, args.debug_dir,
                    {k: channel_sources.get(k, "unknown") for k in sorted(active)})
                debug_written = True
            if frames.ndim == 4:
                for frame in frames:
                    writer.append_data(frame)
            else:
                writer.append_data(frames)
    finally:
        writer.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    _parse(p)
    _main(p.parse_args())
