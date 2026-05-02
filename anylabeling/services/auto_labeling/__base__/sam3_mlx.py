import contextlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np
from PIL import Image

# Suppress Hugging Face Hub / tqdm progress bars before mlx_vlm imports them.
# When mlx-vlm runs inside a Qt worker thread, tqdm writes can hit a broken
# pipe (Errno 32) because stdout/stderr are owned by the GUI process.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


@contextlib.contextmanager
def _silence_streams():
    """Redirect stdout/stderr to /dev/null to avoid BrokenPipeError when
    background-thread loaders try to print progress to a pipe owned by Qt."""
    devnull_out = open(os.devnull, "w")
    devnull_err = open(os.devnull, "w")
    saved_out, saved_err = sys.stdout, sys.stderr
    try:
        sys.stdout = devnull_out
        sys.stderr = devnull_err
        yield
    finally:
        sys.stdout = saved_out
        sys.stderr = saved_err
        devnull_out.close()
        devnull_err.close()


class SegmentAnything3MLXBackend:
    """Thin wrapper around mlx-vlm's Sam3Predictor for SAM 3 inference.

    MLX streams are thread-local: arrays allocated on a stream in one thread
    cannot be evaluated from another. Qt loads the model in one QThread and
    runs each prediction in a fresh QThread, which would fail with
    `RuntimeError: There is no Stream(gpu, 2) in current thread.`. To keep
    every MLX operation on one thread, the backend owns a single-worker
    executor and submits both load and predict through it.
    """

    def __init__(self, model_id: str, sam_version: str = "3") -> None:
        try:
            import mlx_vlm  # noqa: F401  fail fast on missing extra
        except ImportError as e:
            raise ImportError(
                "MLX SAM3 requires mlx-vlm. Install with "
                '`pip install "x-anylabeling-cvhub[mlx]"` '
                "(Apple Silicon / macOS only)."
            ) from e

        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="sam3-mlx"
        )
        self._executor.submit(self._load, model_id, sam_version).result()

    def _load(self, model_id: str, sam_version: str) -> None:
        from mlx_vlm.utils import load_model, get_model_path

        version = str(sam_version).strip()
        if version in ("3.1", "3_1"):
            from mlx_vlm.models.sam3_1.generate import Sam3Predictor
            from mlx_vlm.models.sam3_1.processing_sam3_1 import (
                Sam31Processor as _Processor,
            )
        else:
            from mlx_vlm.models.sam3.generate import Sam3Predictor
            from mlx_vlm.models.sam3.processing_sam3 import (
                Sam3Processor as _Processor,
            )

        with _silence_streams():
            model_path = get_model_path(model_id)
            self._model = load_model(model_path)
            self._processor = _Processor.from_pretrained(str(model_path))
            # score_threshold=0 so the UI confidence slider remains the
            # single source of truth for filtering.
            self._predictor = Sam3Predictor(
                self._model, self._processor, score_threshold=0.0
            )

    def _predict_on_worker(
        self,
        image_pil: Image.Image,
        text: str,
        boxes_xyxy: Optional[np.ndarray],
    ):
        kwargs = {"text_prompt": text}
        if boxes_xyxy is not None and len(boxes_xyxy) > 0:
            kwargs["boxes"] = np.asarray(boxes_xyxy, dtype=np.float32)
        with _silence_streams():
            result = self._predictor.predict(image_pil, **kwargs)
        # Materialize to numpy on the MLX worker thread so the caller never
        # touches mlx arrays from a different thread.
        return (
            np.asarray(result.masks),
            np.asarray(result.scores, dtype=np.float32),
        )

    def predict(
        self,
        cv_image_rgb: np.ndarray,
        text: str,
        boxes_xyxy: Optional[np.ndarray],
        conf_threshold: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        image_pil = Image.fromarray(cv_image_rgb)
        masks, scores = self._executor.submit(
            self._predict_on_worker, image_pil, text, boxes_xyxy
        ).result()

        if scores.size == 0:
            return masks, scores
        keep = scores > conf_threshold
        if not keep.any():
            empty_masks = np.zeros((0,) + masks.shape[1:], dtype=masks.dtype)
            empty_scores = np.zeros((0,), dtype=scores.dtype)
            return empty_masks, empty_scores
        return masks[keep], scores[keep]

    def shutdown(self) -> None:
        if hasattr(self, "_executor") and self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
