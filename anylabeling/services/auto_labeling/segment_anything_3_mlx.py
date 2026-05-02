import os
import time
import traceback
from collections import Counter

import numpy as np
from PyQt6.QtCore import QCoreApplication

from anylabeling.views.labeling.logger import logger
from anylabeling.views.labeling.utils.opencv import qt_img_to_rgb_cv_img

from .__base__.sam3_mlx import SegmentAnything3MLXBackend
from .model import Model
from .segment_anything_3 import SegmentAnything3
from .types import AutoLabelingResult


class SegmentAnything3MLX(SegmentAnything3):
    """Segmentation model using Segment Anything 3 with MLX backend."""

    class Meta:
        required_config_names = [
            "type",
            "name",
            "display_name",
            "model_id",
        ]
        widgets = [
            "edit_text",
            "button_send",
            "output_label",
            "output_select_combobox",
            "button_add_rect",
            "button_clear",
            "button_finish_object",
            "edit_conf",
            "toggle_preserve_existing_annotations",
            "mask_fineness_slider",
            "mask_fineness_value_label",
        ]
        output_modes = {
            "polygon": QCoreApplication.translate("Model", "Polygon"),
            "rectangle": QCoreApplication.translate("Model", "Rectangle"),
            "rotation": QCoreApplication.translate("Model", "Rotation"),
        }
        default_output_mode = "polygon"

    def __init__(self, config_path, on_message) -> None:
        # Bypass SegmentAnything3.__init__ (which downloads ONNX files)
        # and call Model.__init__ directly.
        Model.__init__(self, config_path, on_message)

        model_id = self.config.get("model_id", "mlx-community/sam3-bf16")
        sam_version = str(self.config.get("sam_version", "3"))
        self.backend = SegmentAnything3MLXBackend(
            model_id=model_id, sam_version=sam_version
        )

        self.marks = []
        self.epsilon = self.config.get("epsilon", 0.001)
        self.conf_thres = self.config.get("conf_threshold", 0.5)
        self.replace = True

    def predict_shapes(
        self, image, filename=None, text_prompt=None
    ) -> AutoLabelingResult:
        if image is None:
            return AutoLabelingResult([], replace=False)

        text_prompts = self.split_text_prompts((text_prompt or "").strip())
        if not text_prompts:
            self.on_message(
                QCoreApplication.translate(
                    "Model",
                    "SAM3 (MLX) requires a text prompt.",
                )
            )
            return AutoLabelingResult([], replace=False)

        try:
            total_start = time.perf_counter()
            cv_image = qt_img_to_rgb_cv_img(image, filename)

            boxes = None
            for mark in self.marks:
                if mark.get("type") == "rectangle":
                    x1, y1, x2, y2 = mark["data"]
                    boxes = np.array(
                        [[x1, y1, x2, y2]], dtype=np.float32
                    )
                    break

            shapes = []
            inference_time = 0.0
            postprocess_time = 0.0
            for prompt in text_prompts:
                t0 = time.perf_counter()
                masks, scores = self.backend.predict(
                    cv_image, prompt, boxes, self.conf_thres
                )
                inference_time += time.perf_counter() - t0

                t1 = time.perf_counter()
                shapes.extend(self.post_process(masks, prompt, scores))
                postprocess_time += time.perf_counter() - t1

            output_counts = Counter(s.label for s in shapes)
            output_summary = ",".join(
                f"{lbl}:{cnt}"
                for lbl, cnt in sorted(output_counts.items())
            )
            if not output_summary:
                output_summary = "none"
            total_time = time.perf_counter() - total_start
            logger.info(
                "SAM3-MLX | "
                f"image={os.path.abspath(filename) if filename else ''} | "
                f"prompt={','.join(text_prompts)} | "
                f"output_mode={self.output_mode} | "
                f"conf={self.conf_thres:.4f} | "
                f"inference={inference_time * 1000:.1f}ms | "
                f"postprocess={postprocess_time * 1000:.1f}ms | "
                f"outputs={output_summary} | "
                f"total={total_time * 1000:.1f}ms"
            )
        except Exception as e:  # noqa
            logger.warning("Could not inference MLX SAM3")
            logger.warning(e)
            traceback.print_exc()
            return AutoLabelingResult([], replace=False)

        return AutoLabelingResult(shapes, replace=self.replace)

    def unload(self):
        if hasattr(self, "backend"):
            try:
                self.backend.shutdown()
            except Exception:  # noqa
                pass
            del self.backend
