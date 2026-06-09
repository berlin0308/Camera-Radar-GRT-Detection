"""Simple GRT forward pass test — no data required."""
import sys
import traceback

import torch

GRT_PATH = "/home/nas/polin/cmu-berlin/MSCV-Capstone/GRT/models/grt"
sys.path.insert(0, GRT_PATH)

from deepradar import modules  # noqa: E402
from models.grt import TransformerEncoder, TransformerDecoder  # noqa: E402


def test_encoder_pico():
    """pico config: layers=2, dim=256, patch=[2,8,2,4], input 2ch 4D radar."""
    enc = TransformerEncoder(
        layers=2,
        dim=256,
        ff_ratio=4.0,
        head_dim=64,
        dropout=0.0,
        activation="GELU",
        patch=[2, 8, 2, 4],
        pos_scale=[1.0, 1.0, 1.0, 1.0],
        global_scale=16.0,
        input_channels=2,
        positions="nd",
    ).eval()

    # (batch, doppler, azimuth, elevation, range, channels)
    # patch=[2,8,2,4] → dims must be divisible by patch sizes
    # use D=16, A=8, E=4, R=32 → tokens: 8*1*2*8 = 128
    x = torch.randn(2, 16, 8, 4, 32, 2)
    with torch.no_grad():
        out = enc(x)
    print(f"  encoder output shape: {out.shape}")
    assert out.ndim == 3 and out.shape[0] == 2 and out.shape[2] == 256
    print("  PASS")


def test_encoder_tiny():
    """tiny config: layers=3, dim=384."""
    enc = TransformerEncoder(
        layers=3,
        dim=384,
        ff_ratio=4.0,
        head_dim=64,
        dropout=0.0,
        activation="GELU",
        patch=[2, 8, 2, 4],
        pos_scale=[1.0, 1.0, 1.0, 1.0],
        global_scale=16.0,
        input_channels=2,
        positions="nd",
    ).eval()

    x = torch.randn(1, 16, 8, 4, 32, 2)
    with torch.no_grad():
        out = enc(x)
    print(f"  encoder output shape: {out.shape}")
    assert out.ndim == 3 and out.shape[0] == 1 and out.shape[2] == 384
    print("  PASS")


def test_param_count():
    enc_pico = TransformerEncoder(layers=2, dim=256, patch=[2, 8, 2, 4], input_channels=2)
    enc_tiny = TransformerEncoder(layers=3, dim=384, patch=[2, 8, 2, 4], input_channels=2)
    n_pico = sum(p.numel() for p in enc_pico.parameters())
    n_tiny = sum(p.numel() for p in enc_tiny.parameters())
    print(f"  pico params: {n_pico:,}")
    print(f"  tiny  params: {n_tiny:,}")
    assert n_tiny > n_pico
    print("  PASS")


TESTS = [
    ("encoder_pico forward pass", test_encoder_pico),
    ("encoder_tiny forward pass", test_encoder_tiny),
    ("param count ordering",      test_param_count),
]

passed = failed = 0
for name, fn in TESTS:
    print(f"\n[TEST] {name}")
    try:
        fn()
        passed += 1
    except Exception:
        traceback.print_exc()
        failed += 1

print(f"\n{'='*40}")
print(f"Results: {passed} passed, {failed} failed")
sys.exit(0 if failed == 0 else 1)
