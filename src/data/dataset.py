"""Dataset loading and preprocessing utilities."""
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("FABRIC_DATA_ROOT", r"D:\大创\中期\fabric-defect-detection\data"))

def get_dataset_path(name="tianchi_fabric"):
    return DATA_ROOT / name

def load_yolo_config(dataset="tianchi_fabric"):
    import yaml
    path = get_dataset_path(dataset) / "data.yaml"
    with open(path) as f:
        return yaml.safe_load(f)
