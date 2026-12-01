"""Wrapper for YOLOv8 and YOLOv12 training."""
from pathlib import Path


class YOLOTrainer:
    """Unified trainer for YOLO models."""

    def __init__(self, model_type="yolov12n", data_yaml="data/tianchi_fabric/data.yaml"):
        self.model_type = model_type
        self.data_yaml = data_yaml

    def train(self, epochs=100, imgsz=640, batch=16, device="0"):
        raise NotImplementedError

    def evaluate(self, weights_path):
        raise NotImplementedError
