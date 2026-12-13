"""Dataset loading and preprocessing utilities."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = PROJECT_ROOT / "data"

def get_dataset_path(name="tianchi_fabric"):
    return DATA_ROOT / name

def load_yolo_config(dataset="tianchi_fabric"):
    import yaml

    path = get_dataset_path(dataset) / "data_v2.yaml"
    if not path.exists():
        path = get_dataset_path(dataset) / "data.yaml"
    with open(path) as f:
        return yaml.safe_load(f)
