"""Convert a VisionGuide Frame into YOLO-based VisionGuide detections."""

from __future__ import annotations

import logging
import time
from typing import Any

from app.models import BoundingBox, Detection, Frame

LOGGER = logging.getLogger("visionguide.vision.object_detector")


class ObjectDetector:
    """Run an injected object-detection model against a Frame."""

    def __init__(
        self,
        model: Any,
        device: str | int = 0,
        confidence_threshold: float = 0.25,
    ) -> None:
        if model is None:
            raise ValueError("model must be provided")
        if not isinstance(confidence_threshold, (int, float)):
            raise TypeError("confidence_threshold must be numeric")
        if confidence_threshold < 0.0:
            raise ValueError("confidence_threshold must be non-negative")
        self.model = model
        self.device = device
        self.confidence_threshold = float(confidence_threshold)

    def detect(self, frame: Frame) -> list[Detection]:
        """Run object detection on a Frame and return VisionGuide detections."""
        image = self._get_image(frame)
        inference_started = time.perf_counter()
        try:
            results = self.model(image, device=self.device, verbose=False)
        finally:
            LOGGER.debug(
                "YOLO inference elapsed_seconds=%.3f",
                time.perf_counter() - inference_started,
            )
        return self._convert_results(results)

    def detect_objects(self, frame: Frame) -> list[Detection]:
        """Alias for detect() to keep the detector API explicit."""
        return self.detect(frame)

    def __call__(self, frame: Frame) -> list[Detection]:
        return self.detect(frame)

    def _get_image(self, frame: Frame) -> Any:
        if not isinstance(frame, Frame):
            raise TypeError("frame must be a VisionGuide Frame")

        metadata = frame.metadata or {}
        if "image" not in metadata:
            raise ValueError("frame does not contain an image payload")

        image = metadata["image"]
        if image is None:
            raise ValueError("frame image payload is missing")
        return image

    def _convert_results(self, results: Any) -> list[Detection]:
        detections: list[Detection] = []
        names = getattr(self.model, "names", {}) or {}

        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue

            if hasattr(boxes, "xyxy") and hasattr(boxes, "cls") and hasattr(boxes, "conf"):
                xyxy_values = boxes.xyxy
                cls_values = boxes.cls
                conf_values = boxes.conf
                count = len(xyxy_values)
                for index in range(count):
                    coords = xyxy_values[index]
                    x1, y1, x2, y2 = (float(value) for value in coords[:4])
                    label_index = int(cls_values[index])
                    confidence = float(conf_values[index])
                    if confidence < self.confidence_threshold:
                        continue
                    label_name = names.get(label_index, str(label_index))
                    detections.append(
                        Detection(
                            label=str(label_name),
                            confidence=confidence,
                            bounding_box=BoundingBox(
                                x=x1,
                                y=y1,
                                width=max(0.0, x2 - x1),
                                height=max(0.0, y2 - y1),
                            ),
                            metadata={
                                "class_id": label_index,
                                "source": "yolo",
                            },
                        )
                    )
                continue

            if hasattr(boxes, "__iter__"):
                for box in boxes:
                    if not hasattr(box, "xyxy"):
                        continue
                    coords = box.xyxy
                    if isinstance(coords, (list, tuple)) and len(coords) > 0:
                        x1, y1, x2, y2 = (float(value) for value in coords[0][:4])
                    else:
                        x1, y1, x2, y2 = (float(value) for value in coords[:4])
                    label_index = int(getattr(box, "cls", 0))
                    confidence = float(getattr(box, "conf", 0.0))
                    if confidence < self.confidence_threshold:
                        continue
                    label_name = names.get(label_index, str(label_index))
                    detections.append(
                        Detection(
                            label=str(label_name),
                            confidence=confidence,
                            bounding_box=BoundingBox(
                                x=x1,
                                y=y1,
                                width=max(0.0, x2 - x1),
                                height=max(0.0, y2 - y1),
                            ),
                            metadata={"class_id": label_index, "source": "yolo"},
                        )
                    )

        return detections
