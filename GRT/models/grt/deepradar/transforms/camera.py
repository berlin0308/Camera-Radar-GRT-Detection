"""Camera transforms."""

import numpy as np
from beartype.typing import Any
from jaxtyping import Shaped

from .base import Transform


class CameraAugmentations(Transform):
    """Handle camera-related augmentations.

    Augmentations:

        - `azimuth_flip`: flip the camera left/right.
    """

    def __call__(
        self, data: Shaped[np.ndarray, "t h w *c"], aug: dict[str, Any] = {},
        idx: int = 0
    ) -> Shaped[np.ndarray, "t h w *c"]:
        """Apply camera-related augmentations.

        Args:
            data: stack of input frames, in batch-height-width-channel order.
            aug: data augmentations to apply.

        Returns:
            Stack of frames with augmentations applied uniformly.
        """
        if aug.get("azimuth_flip"):
            # A copy is required here since torch doesn't allow creating
            # tensors from data with negative stride.
            data = np.flip(data, axis=2).copy()
        return data


class CameraResizeNorm(Transform):
    """Resize camera frames and normalize to float32 [0, 1].

    Args:
        height: target frame height.
        width: target frame width.
    """

    def __init__(self, path: str, height: int = 256, width: int = 512) -> None:
        self.height = int(height)
        self.width = int(width)

    def __call__(
        self, data: Shaped[np.ndarray, "t h w c"], aug: dict[str, Any] = {},
        idx: int = 0
    ) -> Shaped[np.ndarray, "t h w c"]:
        try:
            import cv2
        except ImportError as e:
            raise ImportError(
                "opencv-python-headless required for CameraResizeNorm") from e

        frames = []
        for frame in np.asarray(data):
            if aug.get("azimuth_flip"):
                frame = np.flip(frame, axis=1).copy()
            resized = cv2.resize(frame, (self.width, self.height))
            frames.append(resized.astype(np.float32) / 255.0)
        return np.stack(frames, axis=0)
