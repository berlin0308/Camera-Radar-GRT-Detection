"""
Modal app for Cosmos-Transfer2.5 Auto Multiview (Autonomous Vehicle) inference.

Usage:
    # Step 0: Pre-download checkpoints (CPU, cheaper - run once)
    modal run modal_app.py::download_checkpoints

    # Step 1: Download example data + generate control videos
    modal run modal_app.py::prepare_av_example

    # Step 2: Run multiview inference (8x A100-80GB)
    modal run modal_app.py::run_av_multiview

    # Single-view inference (1x A100-80GB, for testing)
    modal run modal_app.py --spec-name edge

    # Smoke generation with spatiotemporal masking (1x A100-80GB)
    modal run modal_app.py --smoke

    # Smoke multiview (3-view, 4x A100-80GB, for LidarGen)
    modal run modal_app.py --smoke-multiview

    # Falling snow with spatiotemporal masking (1x A100-80GB)
    modal run modal_app.py --snow

    # List outputs
    modal run modal_app.py --list-only

    # Download outputs to local
    modal volume get cosmos-outputs / ./local_outputs/
"""

import modal

# ---------------------------------------------------------------------------
# Volumes
# ---------------------------------------------------------------------------
cache_volume = modal.Volume.from_name("cosmos-hf-cache", create_if_missing=True)
output_volume = modal.Volume.from_name("cosmos-outputs", create_if_missing=True)

# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------
transfer25_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04",
        add_python="3.12",
    )
    .apt_install(
        "curl", "ffmpeg", "git", "git-lfs", "tree", "wget",
        "libx11-dev", "libegl1-mesa-dev", "libgl1-mesa-dri", "unzip",
    )
    .run_commands("git lfs install")
    .run_commands(
        "curl -LsSf https://astral.sh/uv/install.sh | sh",
        "ln -sf /root/.local/bin/uv /usr/local/bin/uv",
        "ln -sf /root/.local/bin/uvx /usr/local/bin/uvx",
    )
    .run_commands(
        "cd /opt && git clone https://github.com/nvidia-cosmos/cosmos-transfer2.5.git",
        "cd /opt/cosmos-transfer2.5 && git lfs pull",
    )
    .run_commands(
        "cd /opt/cosmos-transfer2.5 && uv sync --extra=cu128",
    )
    .env({
        "PATH": "/opt/cosmos-transfer2.5/.venv/bin:/usr/local/bin:/usr/bin:/bin",
        "VIRTUAL_ENV": "/opt/cosmos-transfer2.5/.venv",
        "HF_HOME": "/cache/huggingface",
    })
)

app = modal.App("cosmos-transfer25", image=transfer25_image)

WORK_DIR = "/opt/cosmos-transfer2.5"

# ---------------------------------------------------------------------------
# Single-view example specs (robot examples bundled with repo)
# ---------------------------------------------------------------------------
SPEC_MAP = {
    "edge": "assets/robot_example/edge/robot_edge_spec.json",
    "depth": "assets/robot_example/depth/robot_depth_spec.json",
    "seg": "assets/robot_example/seg/robot_seg_spec.json",
    "vis": "assets/robot_example/vis/robot_vis_spec.json",
    "multicontrol": "assets/robot_example/multicontrol/robot_multicontrol_spec.json",
    "distilled_edge": "assets/robot_example/distilled/edge/robot_edge_spec.json",
}


# ===================================================================
# Checkpoint download (CPU-only, cheaper)
# ===================================================================
@app.function(
    volumes={"/cache": cache_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=7200,
    memory=32768,
)
def download_checkpoints():
    """Pre-download model checkpoints to the cache volume.

    Run once: modal run modal_app.py::download_checkpoints
    """
    import os
    import subprocess

    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")

    subprocess.run(["pip", "install", "huggingface_hub[cli]"], check=True, capture_output=True)

    repos = [
        "nvidia/Cosmos-Transfer2.5-2B",
        "nvidia/Cosmos-Predict2-2B",
    ]
    for repo in repos:
        print(f"Downloading {repo}...")
        result = subprocess.run(
            ["huggingface-cli", "download", repo],
            env={**os.environ, "HF_HOME": "/cache/huggingface"},
        )
        if result.returncode != 0:
            print(f"Warning: failed to download {repo} (may need license acceptance)")

    cache_volume.commit()
    print("Checkpoint download complete!")


# ===================================================================
# AV Pipeline: Step 1 - Prepare example data + generate control videos
# ===================================================================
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
def prepare_av_example():
    """Download multiview_example1 data, generate world scenario control videos.

    This is Step 1+2 of the E2E multiview pipeline:
    - Downloads example parquet scene annotations
    - Renders world scenario control videos using OpenGL
    """
    import os
    import subprocess

    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
    env = {**os.environ, "PATH": f"{WORK_DIR}/.venv/bin:" + os.environ.get("PATH", "")}

    print("=== Downloading multiview_example1 data ===")
    subprocess.run(
        ["wget", "-P", f"{WORK_DIR}/assets",
         "https://github.com/nvidia-cosmos/cosmos-dependencies/releases/download/assets/multiview_example1.zip"],
        cwd=WORK_DIR, check=True,
    )
    subprocess.run(
        ["unzip", "-oq", f"{WORK_DIR}/assets/multiview_example1.zip", "-d", f"{WORK_DIR}/assets"],
        cwd=WORK_DIR, check=True,
    )
    print("Example data downloaded.")

    print("=== Generating world scenario control videos ===")
    result = subprocess.run(
        [
            "python", "scripts/generate_control_videos.py",
            "-i", "assets/multiview_example1/scene_annotations",
            "-o", "/outputs/av_control_videos",
        ],
        cwd=WORK_DIR, env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Control video generation failed (exit {result.returncode})")

    output_volume.commit()
    print("Control videos generated at /outputs/av_control_videos/")
    return "Success: control videos ready"


# ===================================================================
# AV Pipeline: Step 2 - Run multiview inference (8 GPUs)
# ===================================================================
@app.function(
    gpu="A100-80GB:8",
    volumes={
        "/cache": cache_volume,
        "/outputs": output_volume,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=7200,
    memory=262144,
)
def run_av_multiview(spec_path: str = ""):
    """Run Auto Multiview inference on 8 GPUs.

    Uses the bundled multiview_example spec by default.
    For custom specs, pass spec_path pointing to a JSON in the output volume.

    modal run modal_app.py::run_av_multiview
    """
    import os
    import subprocess

    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
    env = {
        **os.environ,
        "PATH": f"{WORK_DIR}/.venv/bin:" + os.environ.get("PATH", ""),
        "NCCL_TIMEOUT": "1800",
        "NCCL_P2P_DISABLE": "0",
        "NCCL_IB_DISABLE": "0",
        "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": "1800",
    }

    if not spec_path:
        spec_path = "assets/multiview_example/multiview_spec.json"

    output_dir = "/outputs/av_multiview"

    cmd = [
        "torchrun",
        "--nproc_per_node=8",
        "--master_port=12341",
        "-m", "examples.multiview",
        "-i", spec_path,
        "-o", output_dir,
        "--disable-guardrails",
    ]

    print(f"Running: {' '.join(cmd)}")
    print(f"Working dir: {WORK_DIR}")

    result = subprocess.run(cmd, cwd=WORK_DIR, env=env)

    output_volume.commit()
    cache_volume.commit()

    if result.returncode != 0:
        raise RuntimeError(f"Multiview inference failed (exit {result.returncode})")

    print(f"Multiview inference complete! Output at {output_dir}/")
    return f"Success: outputs at {output_dir}/"


# ===================================================================
# AV Pipeline: 3-view inference for LidarGen (3 GPUs)
# ===================================================================
@app.function(
    gpu="A100-80GB:4",
    volumes={
        "/cache": cache_volume,
        "/outputs": output_volume,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=7200,
    memory=131072,
)
def run_av_3view_lidargen():
    """Run 3-view multiview inference (front_wide, rear_left, rear_right) for LidarGen.

    Only 3 GPUs needed. Output videos can be used as RGB input for Cosmos-Transfer-LidarGen.

    modal run modal_app.py::run_av_3view_lidargen
    """
    import json
    import os
    import subprocess

    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
    env = {
        **os.environ,
        "PATH": f"{WORK_DIR}/.venv/bin:" + os.environ.get("PATH", ""),
        "NCCL_TIMEOUT": "1800",
        "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": "1800",
    }

    spec = {
        "name": "auto_multiview_3view_lidargen",
        "prompt_path": "prompt.txt",
        "fps": 10,
        "save_combined_views": False,
        "front_wide": {
            "input_path": "input_videos/night_front_wide_120fov.mp4",
            "control_path": "world_scenario_videos/ws_front_wide_120fov.mp4",
        },
        "rear_left": {
            "input_path": "input_videos/night_rear_left_70fov.mp4",
            "control_path": "world_scenario_videos/ws_rear_left_70fov.mp4",
        },
        "rear_right": {
            "input_path": "input_videos/night_rear_right_70fov.mp4",
            "control_path": "world_scenario_videos/ws_rear_right_70fov.mp4",
        },
    }

    spec_path = f"{WORK_DIR}/assets/multiview_example/multiview_3view_lidargen_spec.json"
    with open(spec_path, "w") as f:
        json.dump(spec, f, indent=4)

    output_dir = "/outputs/av_3view_lidargen"

    cmd = [
        "torchrun",
        "--nproc_per_node=4",
        "--master_port=12341",
        "-m", "examples.multiview",
        "-i", spec_path,
        "-o", output_dir,
        "--disable-guardrails",
    ]

    print(f"Running: {' '.join(cmd)}")
    print(f"Working dir: {WORK_DIR}")
    print("3-view mode on 4 GPUs: front_wide, rear_left, rear_right (for LidarGen)")

    result = subprocess.run(cmd, cwd=WORK_DIR, env=env)

    output_volume.commit()
    cache_volume.commit()

    if result.returncode != 0:
        raise RuntimeError(f"3-view multiview inference failed (exit {result.returncode})")

    print(f"3-view multiview inference complete! Output at {output_dir}/")
    return f"Success: 3-view outputs at {output_dir}/"


# ===================================================================
# AV Pipeline: E2E with custom scene annotations
# ===================================================================
@app.function(
    gpu="A100-80GB:8",
    volumes={
        "/cache": cache_volume,
        "/outputs": output_volume,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=7200,
    memory=262144,
)
def run_av_e2e(spec_json: str, output_name: str = "av_custom"):
    """Run multiview inference with a custom spec JSON.

    Args:
        spec_json: JSON string with multiview inference parameters
        output_name: Name for the output directory
    """
    import os
    import subprocess

    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
    env = {**os.environ, "PATH": f"{WORK_DIR}/.venv/bin:" + os.environ.get("PATH", "")}

    spec_path = "/tmp/custom_multiview_spec.json"
    output_dir = f"/outputs/{output_name}"

    with open(spec_path, "w") as f:
        f.write(spec_json)

    cmd = [
        "torchrun",
        "--nproc_per_node=8",
        "--master_port=12341",
        "-m", "examples.multiview",
        "-i", spec_path,
        "-o", output_dir,
        "--disable-guardrails",
    ]

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=WORK_DIR, env=env)

    output_volume.commit()
    cache_volume.commit()

    if result.returncode != 0:
        raise RuntimeError(f"Multiview inference failed (exit {result.returncode})")

    print(f"Multiview inference complete! Output at {output_dir}/")
    return f"Success: outputs at {output_dir}/"


# ===================================================================
# Single-view inference (1 GPU, for testing)
# ===================================================================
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
def run_inference(spec_name: str = "edge", model: str = ""):
    """Run single-view inference on a bundled example (1 GPU).

    Args:
        spec_name: One of edge, depth, seg, vis, multicontrol, distilled_edge
        model: Optional model override (e.g. 'edge/distilled')
    """
    import os
    import subprocess

    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")

    spec_rel = SPEC_MAP.get(spec_name)
    if spec_rel is None:
        raise ValueError(f"Unknown spec_name={spec_name}. Choose from: {list(SPEC_MAP.keys())}")

    output_dir = f"/outputs/{spec_name}"
    cmd = [
        "python", "examples/inference.py",
        "-i", spec_rel,
        "-o", output_dir,
        "--disable-guardrails",
    ]
    if model:
        cmd.extend(["--model", model])

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(
        cmd, cwd=WORK_DIR,
        env={**os.environ, "PATH": f"{WORK_DIR}/.venv/bin:" + os.environ.get("PATH", "")},
    )

    output_volume.commit()
    cache_volume.commit()

    if result.returncode != 0:
        raise RuntimeError(f"Inference failed (exit {result.returncode})")

    print(f"Inference complete! Output at {output_dir}/")
    return f"Success: outputs at {output_dir}/"


# ===================================================================
# Smoke: Single-view with spatiotemporal masking (1 GPU)
# ===================================================================
SMOKE_PROMPT = (
    "Dashcam video, driving through a modern urban environment engulfed in "
    "thick, dense smoke. Heavy gray smoke billows across the road from a "
    "nearby building fire, dramatically reducing visibility. The smoke drifts "
    "across multiple lanes, partially obscuring buildings and the horizon. "
    "The road surface, lane markings, and nearby vehicles remain partially "
    "visible through the haze. Diffused sunlight filters through the thick "
    "smoke creating an ominous orange-gray tint. Smoke particles swirl in "
    "the air as the vehicle moves forward."
)

SMOKE_PROMPT_NIGHT = (
    "The video captures a nighttime urban driving scene engulfed in thick, "
    "dense smoke. Heavy smoke billows across the wet street from a nearby "
    "fire, reducing visibility dramatically. The smoke drifts across the "
    "road, partially obscuring the buildings and streetlights. The wet "
    "pavement reflects the diffused, hazy glow of lights through the smoke. "
    "Despite the hazardous conditions, parked cars and road features remain "
    "partially visible. The atmosphere is tense, with the smoke creating an "
    "eerie orange-gray haze illuminated by the streetlights."
)

# Falling snow: dense particles that reduce visibility (same masking as smoke)
SNOW_PROMPT = (
    "Dashcam video, driving in heavy falling snow. Dense snowflakes fill the "
    "air and dramatically reduce visibility. A thick curtain of wind-blown "
    "snow creates a white haze, partially obscuring buildings and the horizon. "
    "The road surface, lane markings, and nearby vehicles remain partially "
    "visible through the snow. Cold, low-visibility winter driving conditions. "
    "Snow particles swirl in the air as the vehicle moves forward."
)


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
def run_smoke_inference(guidance: int = 5):
    """Single-view smoke generation with spatiotemporal masking on car_example.

    Uses depth control + mask_prompt so SAM2 auto-segments road/cars (structure
    preserved) while the prompt drives smoke generation in unmasked regions.

    modal run modal_app.py::run_smoke_inference
    """
    import json
    import os
    import subprocess

    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")

    spec = {
        "name": "car_smoke_spatiotemporal",
        "prompt": SMOKE_PROMPT,
        "video_path": f"{WORK_DIR}/assets/car_example/car_input.mp4",
        "guidance": guidance,
        "depth": {
            "control_path": f"{WORK_DIR}/assets/car_example/depth/car_depth.mp4",
            "control_weight": 1.0,
            "mask_prompt": "road . cars . automobiles . traffic cones . lane markings",
        },
        "edge": {
            "control_weight": 0.3,
        },
    }

    spec_path = "/tmp/car_smoke_spec.json"
    with open(spec_path, "w") as f:
        json.dump(spec, f, indent=4)

    output_dir = "/outputs/smoke"
    cmd = [
        "python", "examples/inference.py",
        "-i", spec_path,
        "-o", output_dir,
        "--disable-guardrails",
    ]

    env = {
        **os.environ,
        "PATH": f"{WORK_DIR}/.venv/bin:" + os.environ.get("PATH", ""),
    }

    print(f"=== Smoke inference (spatiotemporal masking) ===")
    print(f"Guidance: {guidance}")
    print(f"Depth mask_prompt: road . cars . automobiles . traffic cones . lane markings")
    print(f"Edge control_weight: 0.3 (on-the-fly)")
    print(f"Running: {' '.join(cmd)}")

    result = subprocess.run(cmd, cwd=WORK_DIR, env=env)

    output_volume.commit()
    cache_volume.commit()

    if result.returncode != 0:
        raise RuntimeError(f"Smoke inference failed (exit {result.returncode})")

    files = []
    for root, _, fnames in os.walk(output_dir):
        for fn in fnames:
            path = os.path.join(root, fn)
            size = os.path.getsize(path) / 1024 / 1024
            files.append(f"{path} ({size:.1f} MB)")

    summary = "\n".join(files) if files else "No output files found."
    print(f"\n=== Output files ===\n{summary}")
    return f"Smoke inference complete.\n{summary}"


# ===================================================================
# Falling snow: Single-view with spatiotemporal masking (1 GPU)
# ===================================================================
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
def run_snow_inference(guidance: int = 5):
    """Single-view falling snow with spatiotemporal masking on car_example.

    Dense snow particles reduce visibility; depth + mask_prompt preserve
    road/cars structure (same setup as smoke).

    modal run modal_app.py::run_snow_inference
    """
    import json
    import os
    import subprocess

    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")

    spec = {
        "name": "car_snow_spatiotemporal",
        "prompt": SNOW_PROMPT,
        "video_path": f"{WORK_DIR}/assets/car_example/car_input.mp4",
        "guidance": guidance,
        "depth": {
            "control_path": f"{WORK_DIR}/assets/car_example/depth/car_depth.mp4",
            "control_weight": 1.0,
            "mask_prompt": "road . cars . automobiles . traffic cones . lane markings",
        },
        "edge": {
            "control_weight": 0.3,
        },
    }

    spec_path = "/tmp/car_snow_spec.json"
    with open(spec_path, "w") as f:
        json.dump(spec, f, indent=4)

    output_dir = "/outputs/snow"
    cmd = [
        "python", "examples/inference.py",
        "-i", spec_path,
        "-o", output_dir,
        "--disable-guardrails",
    ]

    env = {
        **os.environ,
        "PATH": f"{WORK_DIR}/.venv/bin:" + os.environ.get("PATH", ""),
    }

    print(f"=== Falling snow inference (spatiotemporal masking) ===")
    print(f"Guidance: {guidance}")
    print(f"Depth mask_prompt: road . cars . automobiles . traffic cones . lane markings")
    print(f"Edge control_weight: 0.3 (on-the-fly)")
    print(f"Running: {' '.join(cmd)}")

    result = subprocess.run(cmd, cwd=WORK_DIR, env=env)

    output_volume.commit()
    cache_volume.commit()

    if result.returncode != 0:
        raise RuntimeError(f"Snow inference failed (exit {result.returncode})")

    files = []
    for root, _, fnames in os.walk(output_dir):
        for fn in fnames:
            path = os.path.join(root, fn)
            size = os.path.getsize(path) / 1024 / 1024
            files.append(f"{path} ({size:.1f} MB)")

    summary = "\n".join(files) if files else "No output files found."
    print(f"\n=== Output files ===\n{summary}")
    return f"Snow inference complete.\n{summary}"


# ===================================================================
# Smoke: 3-view multiview with smoke prompt (4 GPUs, for LidarGen)
# ===================================================================
@app.function(
    gpu="A100-80GB:4",
    volumes={
        "/cache": cache_volume,
        "/outputs": output_volume,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=7200,
    memory=131072,
)
def run_smoke_multiview():
    """3-view multiview smoke generation using multiview_example data.

    Uses the same 3 views as LidarGen (front_wide, rear_left, rear_right)
    with a smoke-enhanced prompt. World scenario controls preserve road geometry.

    modal run modal_app.py::run_smoke_multiview
    """
    import json
    import os
    import subprocess

    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
    env = {
        **os.environ,
        "PATH": f"{WORK_DIR}/.venv/bin:" + os.environ.get("PATH", ""),
        "NCCL_TIMEOUT": "1800",
        "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": "1800",
    }

    spec = {
        "name": "auto_multiview_3view_smoke",
        "prompt": SMOKE_PROMPT_NIGHT,
        "fps": 10,
        "save_combined_views": False,
        "front_wide": {
            "input_path": "input_videos/night_front_wide_120fov.mp4",
            "control_path": "world_scenario_videos/ws_front_wide_120fov.mp4",
        },
        "rear_left": {
            "input_path": "input_videos/night_rear_left_70fov.mp4",
            "control_path": "world_scenario_videos/ws_rear_left_70fov.mp4",
        },
        "rear_right": {
            "input_path": "input_videos/night_rear_right_70fov.mp4",
            "control_path": "world_scenario_videos/ws_rear_right_70fov.mp4",
        },
    }

    spec_path = f"{WORK_DIR}/assets/multiview_example/multiview_3view_smoke_spec.json"
    with open(spec_path, "w") as f:
        json.dump(spec, f, indent=4)

    output_dir = "/outputs/smoke_multiview"

    cmd = [
        "torchrun",
        "--nproc_per_node=4",
        "--master_port=12341",
        "-m", "examples.multiview",
        "-i", spec_path,
        "-o", output_dir,
        "--disable-guardrails",
    ]

    print(f"=== Smoke multiview (3-view for LidarGen) ===")
    print(f"Views: front_wide, rear_left, rear_right")
    print(f"Running: {' '.join(cmd)}")
    print(f"Working dir: {WORK_DIR}")

    result = subprocess.run(cmd, cwd=WORK_DIR, env=env)

    output_volume.commit()
    cache_volume.commit()

    if result.returncode != 0:
        raise RuntimeError(f"Smoke multiview inference failed (exit {result.returncode})")

    files = []
    for root, _, fnames in os.walk(output_dir):
        for fn in fnames:
            path = os.path.join(root, fn)
            size = os.path.getsize(path) / 1024 / 1024
            files.append(f"{path} ({size:.1f} MB)")

    summary = "\n".join(files) if files else "No output files found."
    print(f"\n=== Output files ===\n{summary}")
    return f"Smoke multiview complete.\n{summary}"


# ===================================================================
# Smoke LidarGen: add smoke to LidarGen sample front camera (1 GPU)
# ===================================================================
LIDARGEN_DATA_KEY = "14d2ed36-1afa-11ed-88ea-00044bf65d5c_1660389768178294_1660389788178294"


@app.function(
    gpu="A100-80GB",
    volumes={
        "/cache": cache_volume,
        "/outputs": output_volume,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=7200,
    memory=65536,
)
def run_smoke_lidargen_front(guidance: int = 5):
    """Add smoke to LidarGen sample dataset's front camera via Transfer2.5.

    Reads /outputs/lidargen_front/{data_key}.mp4 (extracted by
    modal_lidargen.py::extract_front_camera), runs single-view inference
    with smoke prompt + spatiotemporal masking, saves result as
    /outputs/lidargen_front/{data_key}_smoke.mp4.

    modal run modal_app.py::run_smoke_lidargen_front
    """
    import json
    import os
    import subprocess

    os.environ["HF_TOKEN"] = os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
    output_volume.reload()

    data_key = LIDARGEN_DATA_KEY
    front_mp4 = f"/outputs/lidargen_front/{data_key}.mp4"

    if not os.path.exists(front_mp4):
        raise FileNotFoundError(
            f"Front camera not found: {front_mp4}\n"
            "Run modal_lidargen.py::extract_front_camera first."
        )

    output_dir = "/outputs/lidargen_front_smoke_output"
    spec = {
        "name": "lidargen_front_smoke",
        "prompt": SMOKE_PROMPT,
        "video_path": front_mp4,
        "guidance": guidance,
        "depth": {
            "control_weight": 1.0,
            "mask_prompt": "road . cars . automobiles . lane markings",
        },
        "edge": {
            "control_weight": 0.3,
        },
    }

    spec_path = "/tmp/lidargen_front_smoke_spec.json"
    with open(spec_path, "w") as f:
        json.dump(spec, f, indent=4)

    cmd = [
        "python", "examples/inference.py",
        "-i", spec_path,
        "-o", output_dir,
        "--disable-guardrails",
    ]

    env = {
        **os.environ,
        "PATH": f"{WORK_DIR}/.venv/bin:" + os.environ.get("PATH", ""),
    }

    print(f"=== Smoke generation for LidarGen front camera ===")
    print(f"Input: {front_mp4}")
    print(f"Running: {' '.join(cmd)}")

    result = subprocess.run(cmd, cwd=WORK_DIR, env=env)

    if result.returncode != 0:
        output_volume.commit()
        raise RuntimeError(f"Smoke inference failed (exit {result.returncode})")

    smoke_output = f"{output_dir}/lidargen_front_smoke.mp4"
    smoke_dest = f"/outputs/lidargen_front/{data_key}_smoke.mp4"

    if os.path.exists(smoke_output):
        import shutil
        shutil.copy2(smoke_output, smoke_dest)
        print(f"Smoke video saved to {smoke_dest}")
    else:
        for root, _, fnames in os.walk(output_dir):
            for fn in fnames:
                if fn.endswith(".mp4") and "control" not in fn and "mask" not in fn:
                    src = os.path.join(root, fn)
                    import shutil
                    shutil.copy2(src, smoke_dest)
                    print(f"Smoke video saved to {smoke_dest} (from {fn})")
                    break

    output_volume.commit()
    cache_volume.commit()

    files = []
    for root, _, fnames in os.walk(output_dir):
        for fn in fnames:
            path = os.path.join(root, fn)
            size = os.path.getsize(path) / 1024 / 1024
            files.append(f"{path} ({size:.1f} MB)")

    summary = "\n".join(files) if files else "No output files found."
    print(f"\n=== Output files ===\n{summary}")
    return f"Smoke for LidarGen front camera complete.\n{summary}"


# ===================================================================
# Utility: list outputs
# ===================================================================
@app.function(
    volumes={"/outputs": output_volume},
    timeout=300,
)
def list_outputs():
    """List all files in the output volume."""
    import os
    for root, _, files in os.walk("/outputs"):
        for f in files:
            path = os.path.join(root, f)
            size = os.path.getsize(path)
            print(f"{path}  ({size / 1024 / 1024:.1f} MB)")


# ===================================================================
# Local entrypoint
# ===================================================================
@app.local_entrypoint()
def main(
    spec_name: str = "edge",
    model: str = "",
    list_only: bool = False,
    av_multiview: bool = False,
    av_3view: bool = False,
    av_prepare: bool = False,
    smoke: bool = False,
    smoke_multiview: bool = False,
    smoke_lidargen_front: bool = False,
    snow: bool = False,
):
    """Local entrypoint for Modal CLI.

    Usage:
        modal run modal_app.py --av-prepare             # Step 1: prepare control videos
        modal run modal_app.py --av-3view                # 3-view for LidarGen (3 GPUs)
        modal run modal_app.py --av-multiview            # full 7-view (8 GPUs)
        modal run modal_app.py --spec-name edge          # single-view test
        modal run modal_app.py --smoke                   # smoke + spatiotemporal mask (1 GPU)
        modal run modal_app.py --smoke-multiview         # smoke 3-view for LidarGen (4 GPUs)
        modal run modal_app.py --smoke-lidargen-front    # smoke on LidarGen front (Step 2 of pipeline)
        modal run modal_app.py --snow                    # falling snow + spatiotemporal mask (1 GPU)
        modal run modal_app.py --list-only               # list outputs
    """
    if list_only:
        list_outputs.remote()
    elif av_prepare:
        result = prepare_av_example.remote()
        print(result)
    elif av_3view:
        result = run_av_3view_lidargen.remote()
        print(result)
    elif av_multiview:
        result = run_av_multiview.remote()
        print(result)
    elif smoke:
        result = run_smoke_inference.remote()
        print(result)
    elif smoke_multiview:
        result = run_smoke_multiview.remote()
        print(result)
    elif smoke_lidargen_front:
        result = run_smoke_lidargen_front.remote()
        print(result)
    elif snow:
        result = run_snow_inference.remote()
        print(result)
    else:
        result = run_inference.remote(spec_name=spec_name, model=model)
        print(result)
