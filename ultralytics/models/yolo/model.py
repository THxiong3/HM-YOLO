# HM-YOLO, AGPL-3.0 license
"""Detection-only model wrapper for HM-YOLO."""

from ultralytics.engine.model import Model
from ultralytics.models import yolo
from ultralytics.nn.tasks import DetectionModel


class YOLO(Model):
    """HM-YOLO detector backed by the Ultralytics training and inference runtime."""

    def __init__(self, model="hm-yolo-s.yaml", task="detect", verbose=False):
        super().__init__(model=model, task=task, verbose=verbose)

    @property
    def task_map(self):
        """Return the detection-only HM-YOLO implementation mapping."""
        return {
            "detect": {
                "model": DetectionModel,
                "trainer": yolo.detect.DetectionTrainer,
                "validator": yolo.detect.DetectionValidator,
                "predictor": yolo.detect.DetectionPredictor,
            }
        }
