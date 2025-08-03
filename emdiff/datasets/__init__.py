from pathlib import Path

import emdiff.datasets.metr_la
import emdiff.datasets.madridspeed
from emdiff.datasets._registry import get_dataset


def create_dataset(name: str, root: str | Path = None, *args, **kwargs):
    dataset_cls = get_dataset(name)
    return dataset_cls(root=root, *args, **kwargs)
