"""
Modal app for Cosmos-Transfer-LidarGen inference.
Generates LiDAR range maps from multi-view RGB images using sample dataset.

Usage:
    # Step 0: Download checkpoints + sample dataset (run once)
    modal run modal_lidargen.py::download_assets

    # Step 1: Run LidarGen inference (1x A100-80GB)
    modal run modal_lidargen.py::run_lidargen

    # Smoke pipeline: full 3-step pipeline
    modal run modal_lidargen.py --smoke-pipeline

    # Smoke pipeline: individual steps
    modal run modal_lidargen.py::extract_front_camera
    modal run modal_app.py::run_smoke_lidargen_front
    modal run modal_lidargen.py::run_smoke_lidargen

    # Download outputs
    modal volume get cosmos-outputs lidargen/ ./outputs/lidargen/
"""

import os

import modal

cache_volume = modal.Volume.from_name("cosmos-hf-cache", create_if_missing=True)
output_volume = modal.Volume.from_name("cosmos-outputs", create_if_missing=True)

WORK_DIR = "/workspace/cosmos-transfer-lidargen"

_script_dir = os.path.dirname(os.path.abspath(__file__))
_cosmos_lidargen_local = os.path.join(_script_dir, "cosmos-transfer-lidargen")

lidargen_image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/pytorch:24.10-py3",
    )
    .apt_install(
        "git", "tree", "ffmpeg", "wget", "unzip",
        "libnss3", "libatk-bridge2.0-0", "libcups2",
        "libxcomposite1", "libxdamage1", "libxfixes3", "libxrandr2",
        "libgbm1", "libxkbcommon0", "libpango-1.0-0", "libcairo2",
    )
    .run_commands(
        "cd /workspace && git clone https://github.com/nv-tlabs/Cosmos-Drive-Dreams.git",
        f"ln -sf /workspace/Cosmos-Drive-Dreams/cosmos-transfer-lidargen {WORK_DIR}",
    )
    .run_commands(
        "pip install --no-deps megatron-core==0.11.0",
        "pip install einops omegaconf hydra-core jaxtyping kaleido "
        "pyquaternion av lru-dict 'OpenEXR==3.2.3' plotly open3d "
        "huggingface-hub imageio imageio-ffmpeg decord loguru "
        "iopath mediapy attrs boto3 termcolor webdataset scikit-image "
        "diffusers transformers safetensors accelerate",
        "plotly_get_chrome || kaleido_get_chrome || true",
    )
    .env({
        "PYTHONPATH": WORK_DIR,
        "HF_HOME": "/cache/huggingface",
        "CUDA_HOME": "/usr/local/cuda",
    })
)
if os.path.isdir(_cosmos_lidargen_local):
    lidargen_image = lidargen_image.add_local_dir(_cosmos_lidargen_local, WORK_DIR)

app = modal.App("cosmos-lidargen", image=lidargen_image)


@app.function(
    volumes={"/cache": cache_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
    memory=32768,
)
def download_assets():
    """Download LidarGen checkpoints and sample dataset.

    modal run modal_lidargen.py::download_assets
    """
    import os
    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")

    from huggingface_hub import snapshot_download

    print("=== 1/3 Downloading LidarGen model checkpoint ===")
    snapshot_download(
        repo_id="nvidia/Cosmos-Transfer-LidarGen",
        local_dir=f"{WORK_DIR}/checkpoints/Cosmos-Transfer-LidarGen",
        cache_dir="/cache/huggingface",
    )
    print("Done: LidarGen model.")

    print("=== 2/3 Downloading LiDAR Tokenizer checkpoint ===")
    snapshot_download(
        repo_id="nvidia/Cosmos-Tokenizer-CI8x8-Lidar",
        local_dir=f"{WORK_DIR}/checkpoints/Cosmos-Tokenizer-CI8x8-Lidar",
        cache_dir="/cache/huggingface",
    )
    print("Done: LiDAR Tokenizer.")

    print("=== 3/3 Downloading sample dataset ===")
    snapshot_download(
        repo_id="nvidia/Cosmos-Transfer-LidarGen-Example",
        local_dir=f"{WORK_DIR}/datasets",
        repo_type="dataset",
        cache_dir="/cache/huggingface",
    )
    print("Done: Sample dataset.")

    cache_volume.commit()
    print("=== All assets downloaded and cached! ===")


@app.function(
    gpu="A100-80GB",
    volumes={
        "/cache": cache_volume,
        "/outputs": output_volume,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
    memory=65536,
)
def run_lidargen(save_iter: int = 1):
    """Run LidarGen inference (RGB -> LiDAR) on sample data with 1x A100.

    modal run modal_lidargen.py::run_lidargen
    """
    import os
    import subprocess

    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")

    ckpt_path = f"{WORK_DIR}/checkpoints/Cosmos-Transfer-LidarGen/model.pt"
    dataset_dir = f"{WORK_DIR}/datasets"
    output_dir = "/outputs/lidargen"

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(ckpt_path):
        print("Checkpoints not found, downloading from HuggingFace...")
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="nvidia/Cosmos-Transfer-LidarGen",
            local_dir=f"{WORK_DIR}/checkpoints/Cosmos-Transfer-LidarGen",
            cache_dir="/cache/huggingface",
        )
        snapshot_download(
            repo_id="nvidia/Cosmos-Tokenizer-CI8x8-Lidar",
            local_dir=f"{WORK_DIR}/checkpoints/Cosmos-Tokenizer-CI8x8-Lidar",
            cache_dir="/cache/huggingface",
        )
        snapshot_download(
            repo_id="nvidia/Cosmos-Transfer-LidarGen-Example",
            local_dir=dataset_dir,
            repo_type="dataset",
            cache_dir="/cache/huggingface",
        )

    pipeline_file = f"{WORK_DIR}/cosmos_predict1/diffusion/inference/imagetolidar_pipeline.py"
    with open(pipeline_file, "r") as f:
        src = f.read()
    patched = False
    if "apply_motion_compensation_impl" not in src.split("import")[0]:
        src = src.replace(
            "from cosmos_predict1.utils.lidar_rangemap import "
            "undo_row_col_temporal_repeat, unnormalize_and_reduce_channels, "
            "range_map_to_point_cloud, colorcode_depth_maps, project_lidar_to_rgb_impl",
            "from cosmos_predict1.utils.lidar_rangemap import "
            "undo_row_col_temporal_repeat, unnormalize_and_reduce_channels, "
            "range_map_to_point_cloud, colorcode_depth_maps, project_lidar_to_rgb_impl, "
            "apply_motion_compensation_impl",
        )
        patched = True
    if "self.args.save_iter" not in src or "c_iter_idx >= self.args.save_iter" not in src:
        src = src.replace(
            "del data_batch\n"
            "                torch.cuda.empty_cache()",
            "del data_batch\n"
            "                torch.cuda.empty_cache()\n"
            "                if c_iter_idx + 1 >= self.args.save_iter:\n"
            "                    log.info(f'Reached max iterations {self.args.save_iter}, stopping.')\n"
            "                    break",
        )
        patched = True
    if patched:
        with open(pipeline_file, "w") as f:
            f.write(src)
        print("Patched: missing import + iteration limit")

    print("=== Checking assets ===")
    subprocess.run(["tree", "-L", "2", f"{WORK_DIR}/checkpoints"], cwd=WORK_DIR)
    subprocess.run(["tree", "-L", "1", f"{WORK_DIR}/datasets/lidar_dataset_release"], cwd=WORK_DIR)

    cmd = [
        "torchrun",
        "--master_port=29502",
        "--nproc_per_node=1",
        "cosmos_predict1/diffusion/inference/imagetolidar_cli.py",
        "--save_dir", output_dir,
        "--checkpoint", ckpt_path,
        "--experiment", "text2world_imagetolidar",
        "--filter_outlier",
        "--save_iter", str(save_iter),
        "--", "experiment=text2world_imagetolidar",
        "dataloader_train.batch_size=1",
    ]

    env = {
        **os.environ,
        "PYTHONPATH": WORK_DIR,
        "CUDA_HOME": "/usr/local/cuda",
    }

    print(f"\n=== Running LidarGen inference ===")
    print(f"Command: {' '.join(cmd)}")
    print(f"Working dir: {WORK_DIR}")
    print()

    result = subprocess.run(cmd, cwd=WORK_DIR, env=env)

    output_volume.commit()

    if result.returncode != 0:
        raise RuntimeError(f"LidarGen inference failed (exit {result.returncode})")

    files = []
    for root, _, fnames in os.walk(output_dir):
        for f in fnames:
            path = os.path.join(root, f)
            size = os.path.getsize(path) / 1024 / 1024
            files.append(f"{path} ({size:.1f} MB)")

    summary = "\n".join(files) if files else "No output files found."
    print(f"\n=== Output files ===\n{summary}")
    return f"LidarGen inference complete.\n{summary}"


# Fallback data_key if lidar_split.lst is unavailable (e.g. Example dataset)
FIRST_DATA_KEY = "14d2ed36-1afa-11ed-88ea-00044bf65d5c_1660389768178294_1660389788178294"


def _get_first_data_key():
    """Read first data_key from assets/lidar/lidar_split.lst."""
    import os
    split_path = f"{WORK_DIR}/assets/lidar/lidar_split.lst"
    if not os.path.exists(split_path):
        return FIRST_DATA_KEY
    with open(split_path, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                return line
    return FIRST_DATA_KEY


@app.function(
    gpu="A100-80GB",
    volumes={
        "/cache": cache_volume,
        "/outputs": output_volume,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
    memory=65536,
)
def extract_front_camera():
    """Extract front camera MP4 + metadata from LidarGen sample dataset.

    Copies to /outputs/lidargen_front/ so Transfer2.5 can read it from
    the shared volume.

    modal run modal_lidargen.py::extract_front_camera
    """
    import os
    import shutil
    import numpy as np

    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")

    dataset_root = f"{WORK_DIR}/datasets/lidar_dataset_release"
    if not os.path.exists(dataset_root):
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id="nvidia/Cosmos-Transfer-LidarGen-Example",
            local_dir=f"{WORK_DIR}/datasets",
            repo_type="dataset",
            cache_dir="/cache/huggingface",
        )

    data_key = _get_first_data_key()
    out_dir = "/outputs/lidargen_front"
    os.makedirs(out_dir, exist_ok=True)

    front_mp4 = f"{dataset_root}/ftheta_camera_front_wide_120fov/{data_key}.mp4"
    meta_npz = f"{dataset_root}/metadata/{data_key}.npz"

    shutil.copy2(front_mp4, f"{out_dir}/{data_key}.mp4")
    shutil.copy2(meta_npz, f"{out_dir}/{data_key}_metadata.npz")

    metadata = np.load(meta_npz, allow_pickle=True)
    frame_indices = np.array(metadata["frame_indices"])
    frame_indices_int = frame_indices.astype(int) if frame_indices.dtype.kind != 'i' else frame_indices
    print(f"Extracted front camera: {front_mp4}")
    print(f"  data_key: {data_key}")
    print(f"  frame_indices shape: {frame_indices.shape}, dtype: {frame_indices.dtype}")
    print(f"  frame_indices range: [{frame_indices_int.min()}, {frame_indices_int.max()}]")

    import subprocess
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,nb_frames,r_frame_rate",
         "-of", "csv=p=0", front_mp4],
        capture_output=True, text=True,
    )
    print(f"  video info: {result.stdout.strip()}")

    output_volume.commit()
    print(f"\nFiles saved to {out_dir}/")
    return f"Extracted {data_key} front camera to {out_dir}/"


@app.function(
    gpu="A100-80GB",
    volumes={
        "/cache": cache_volume,
        "/outputs": output_volume,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
    memory=65536,
)
def run_smoke_lidargen(save_iter: int = 1):
    """Run LidarGen with smoke-augmented front camera from Transfer2.5.

    Expects /outputs/lidargen_front/{data_key}_smoke.mp4 to exist
    (produced by modal_app.py::run_smoke_lidargen_front).

    modal run modal_lidargen.py::run_smoke_lidargen
    """
    import os
    import shutil
    import subprocess
    import numpy as np

    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")

    data_key = _get_first_data_key()
    smoke_mp4 = f"/outputs/lidargen_front/{data_key}_smoke.mp4"
    output_volume.reload()

    if not os.path.exists(smoke_mp4):
        raise FileNotFoundError(
            f"Smoke video not found: {smoke_mp4}\n"
            "Run modal_app.py::run_smoke_lidargen_front first."
        )

    ckpt_path = f"{WORK_DIR}/checkpoints/Cosmos-Transfer-LidarGen/model.pt"
    dataset_root = f"{WORK_DIR}/datasets/lidar_dataset_release"

    if not os.path.exists(ckpt_path):
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id="nvidia/Cosmos-Transfer-LidarGen",
            local_dir=f"{WORK_DIR}/checkpoints/Cosmos-Transfer-LidarGen",
            cache_dir="/cache/huggingface",
        )
        snapshot_download(
            repo_id="nvidia/Cosmos-Tokenizer-CI8x8-Lidar",
            local_dir=f"{WORK_DIR}/checkpoints/Cosmos-Tokenizer-CI8x8-Lidar",
            cache_dir="/cache/huggingface",
        )
        snapshot_download(
            repo_id="nvidia/Cosmos-Transfer-LidarGen-Example",
            local_dir=f"{WORK_DIR}/datasets",
            repo_type="dataset",
            cache_dir="/cache/huggingface",
        )

    front_dir = f"{dataset_root}/ftheta_camera_front_wide_120fov"
    orig_mp4 = f"{front_dir}/{data_key}.mp4"
    backup_mp4 = f"{front_dir}/{data_key}.mp4.bak"

    print(f"=== Replacing front camera with smoke version ===")
    shutil.copy2(orig_mp4, backup_mp4)

    metadata = np.load(f"{dataset_root}/metadata/{data_key}.npz", allow_pickle=True)
    frame_indices = np.array(metadata["frame_indices"])
    frame_indices_int = frame_indices.astype(int) if frame_indices.dtype.kind != 'i' else frame_indices
    max_frame_needed = int(frame_indices_int.max())
    print(f"  Max frame index needed: {max_frame_needed}")

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames",
         "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
         "-of", "csv=p=0", smoke_mp4],
        capture_output=True, text=True,
    )
    smoke_frames = int(probe.stdout.strip())
    print(f"  Smoke video frames: {smoke_frames}")

    if smoke_frames <= max_frame_needed:
        print(f"  Smoke video too short ({smoke_frames} < {max_frame_needed + 1}), "
              "padding with frame repetition...")
        padded_mp4 = f"/tmp/{data_key}_smoke_padded.mp4"
        repeats = (max_frame_needed // smoke_frames) + 2
        filter_str = f"loop={repeats}:size={smoke_frames}:start=0"
        subprocess.run(
            ["ffmpeg", "-y", "-i", smoke_mp4,
             "-vf", filter_str,
             "-frames:v", str(max_frame_needed + 10),
             "-c:v", "libx264", "-crf", "18", padded_mp4],
            check=True, capture_output=True,
        )
        shutil.copy2(padded_mp4, orig_mp4)
        print(f"  Padded smoke video copied to {orig_mp4}")
    else:
        shutil.copy2(smoke_mp4, orig_mp4)
        print(f"  Smoke video copied to {orig_mp4}")

    smoke_split = f"{WORK_DIR}/assets/lidar/lidar_split_smoke.lst"
    with open(smoke_split, "w") as f:
        f.write(data_key + "\n")
    print(f"  Custom split list: {smoke_split}")

    configs_file = f"{WORK_DIR}/cosmos_predict1/diffusion/training/datasets/lidar_dataset/configs.py"
    with open(configs_file, "r") as f:
        cfg_src = f.read()
    if "lidar_split_smoke.lst" not in cfg_src:
        cfg_src = cfg_src.replace(
            '"filter_list_path": "assets/lidar/lidar_split.lst"',
            '"filter_list_path": "assets/lidar/lidar_split_smoke.lst"',
        )
        with open(configs_file, "w") as f:
            f.write(cfg_src)
        print("  Patched configs.py to use smoke split list")

    pipeline_file = f"{WORK_DIR}/cosmos_predict1/diffusion/inference/imagetolidar_pipeline.py"
    with open(pipeline_file, "r") as f:
        src = f.read()
    patched = False
    if "apply_motion_compensation_impl" not in src.split("import")[0]:
        src = src.replace(
            "from cosmos_predict1.utils.lidar_rangemap import "
            "undo_row_col_temporal_repeat, unnormalize_and_reduce_channels, "
            "range_map_to_point_cloud, colorcode_depth_maps, project_lidar_to_rgb_impl",
            "from cosmos_predict1.utils.lidar_rangemap import "
            "undo_row_col_temporal_repeat, unnormalize_and_reduce_channels, "
            "range_map_to_point_cloud, colorcode_depth_maps, project_lidar_to_rgb_impl, "
            "apply_motion_compensation_impl",
        )
        patched = True
    if "self.args.save_iter" not in src or "c_iter_idx >= self.args.save_iter" not in src:
        src = src.replace(
            "del data_batch\n"
            "                torch.cuda.empty_cache()",
            "del data_batch\n"
            "                torch.cuda.empty_cache()\n"
            "                if c_iter_idx + 1 >= self.args.save_iter:\n"
            "                    log.info(f'Reached max iterations {self.args.save_iter}, stopping.')\n"
            "                    break",
        )
        patched = True
    if patched:
        with open(pipeline_file, "w") as f:
            f.write(src)
        print("  Patched pipeline: missing import + iteration limit")

    output_dir = "/outputs/lidargen_smoke"
    os.makedirs(output_dir, exist_ok=True)

    cmd = [
        "torchrun",
        "--master_port=29502",
        "--nproc_per_node=1",
        "cosmos_predict1/diffusion/inference/imagetolidar_cli.py",
        "--save_dir", output_dir,
        "--checkpoint", ckpt_path,
        "--experiment", "text2world_imagetolidar",
        "--filter_outlier",
        "--save_iter", str(save_iter),
        "--", "experiment=text2world_imagetolidar",
        "dataloader_train.batch_size=1",
    ]

    env = {
        **os.environ,
        "PYTHONPATH": WORK_DIR,
        "CUDA_HOME": "/usr/local/cuda",
    }

    print(f"\n=== Running LidarGen with smoke front camera ===")
    if os.path.isfile(f"{WORK_DIR}/cosmos_predict1/diffusion/inference/imagetolidar_pipeline.py"):
        with open(f"{WORK_DIR}/cosmos_predict1/diffusion/inference/imagetolidar_pipeline.py") as f:
            if "_lidar.npz" in f.read():
                print("  Using local pipeline (saves *_lidar.npz)")
    print(f"Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=WORK_DIR, env=env)

    shutil.copy2(backup_mp4, orig_mp4)
    os.remove(backup_mp4)
    print("Restored original front camera MP4")

    output_volume.commit()

    if result.returncode != 0:
        raise RuntimeError(f"Smoke LidarGen failed (exit {result.returncode})")

    files = []
    for root, _, fnames in os.walk(output_dir):
        for fn in fnames:
            path = os.path.join(root, fn)
            size = os.path.getsize(path) / 1024 / 1024
            files.append(f"{path} ({size:.1f} MB)")

    summary = "\n".join(files) if files else "No output files found."
    print(f"\n=== Output files ===\n{summary}")
    return f"Smoke LidarGen complete.\n{summary}"


def _download_smoke_outputs(script_dir: str) -> None:
    """Download smoke pipeline outputs from Modal volume to local outputs/."""
    import subprocess
    out_root = os.path.join(script_dir, "outputs", "smoke_pipeline")
    os.makedirs(out_root, exist_ok=True)
    for remote in ["lidargen_front", "lidargen_front_smoke_output", "lidargen_smoke"]:
        r = subprocess.run(
            ["modal", "volume", "get", "cosmos-outputs", f"{remote}/", out_root],
            cwd=script_dir,
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            print(f"  Downloaded {remote}/ -> {out_root}")
        else:
            print(f"  Skip {remote}/ (not found or empty): {(r.stderr or r.stdout or '')[:100]}")
    print(f"\nIntermediate results saved to: {out_root}")


@app.local_entrypoint()
def main(
    save_iter: int = 1,
    smoke_pipeline: bool = False,
    smoke_step3_only: bool = False,
    use_local_smoke: str = "",
    download_outputs: bool = False,
):
    """Local entrypoint for Modal CLI.

    Usage:
        modal run modal_lidargen.py                    # Run LidarGen on sample data
        modal run modal_lidargen.py --smoke-pipeline   # Full smoke pipeline (3 steps)
        modal run modal_lidargen.py --smoke-step3-only # Run only Step 3 (requires smoke video)
        modal run modal_lidargen.py --use-local-smoke outputs/smoke/car_smoke_spatiotemporal.mp4
        modal run modal_lidargen.py --download-outputs  # Download pipeline outputs to local
    """
    import subprocess
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_key = FIRST_DATA_KEY

    if download_outputs:
        print("=== Downloading smoke pipeline outputs ===")
        _download_smoke_outputs(script_dir)
        return

    if use_local_smoke:
        smoke_path = os.path.join(script_dir, use_local_smoke) if not os.path.isabs(use_local_smoke) else use_local_smoke
        if not os.path.exists(smoke_path):
            raise FileNotFoundError(f"Local smoke video not found: {smoke_path}")
        print(f"=== Uploading local smoke video: {smoke_path} ===")
        remote_path = f"lidargen_front/{data_key}_smoke.mp4"
        r = subprocess.run(
            ["modal", "volume", "put", "cosmos-outputs", smoke_path, remote_path],
            cwd=script_dir,
        )
        if r.returncode != 0:
            raise RuntimeError(f"Failed to upload smoke video (exit {r.returncode})")
        print(f"  Uploaded to {remote_path}")
        print("\n=== Step 3: Run LidarGen with smoke front camera ===")
        result = run_smoke_lidargen.remote(save_iter=save_iter)
        print(result)
        print("\n=== Downloading outputs ===")
        _download_smoke_outputs(script_dir)
        return result

    if smoke_step3_only:
        print("=== Step 3 only: Run LidarGen with smoke front camera ===")
        result = run_smoke_lidargen.remote(save_iter=save_iter)
        print(result)
        print("\n=== Downloading outputs ===")
        _download_smoke_outputs(script_dir)
        return result

    if smoke_pipeline:
        import subprocess
        modal_app_path = os.path.join(script_dir, "modal_app.py")

        print("=== Step 1: Extract front camera ===")
        result1 = extract_front_camera.remote()
        print(result1)

        print("\n=== Step 2: Add smoke via Transfer2.5 ===")
        result2 = subprocess.run(
            ["modal", "run", f"{modal_app_path}::run_smoke_lidargen_front"],
            cwd=script_dir,
        )
        if result2.returncode != 0:
            raise RuntimeError(f"Step 2 failed (exit {result2.returncode})")

        print("\n=== Step 3: Run LidarGen with smoke front camera ===")
        result3 = run_smoke_lidargen.remote(save_iter=save_iter)
        print(result3)

        print("\n=== Downloading outputs to local ===")
        _download_smoke_outputs(script_dir)
        return result3

    result = run_lidargen.remote(save_iter=save_iter)
    print(result)
    return result
