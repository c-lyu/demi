import os
import yaml
import random
from addict import Dict
from pathlib import Path
import numpy as np
import torch

from emdiff.missing import create_missing_pattern


def get_subset_indices(dataset):
    n_samples = len(dataset)
    length = dataset.target.shape[0]
    window = dataset.window
    
    indices = torch.arange(0, n_samples, window)
    
    remainder_samples = length % window
    if remainder_samples > 0:
        last_idx = n_samples - 1
        indices = torch.cat([indices, torch.tensor([last_idx])])
    
    return indices, remainder_samples


def remove_overlap_steps(tensor, remainder_samples, window):
    # tensor: [t, n, f]
    if remainder_samples > 0:
        tensor = torch.cat([
            tensor[:-window],
            tensor[-remainder_samples:]
        ])
    return tensor


def get_device(device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return device


def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # torch.backends.cudnn.deterministic = True


def load_yaml(file_path: str) -> dict:
    with open(file_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return Dict(config)


def get_mask(mask_config, dataset, split="full", save_mask=True):
    def load_or_create_mask(name, params, split="full"):
        params_str = "_".join(str(v) for v in params.values())
        (cache_dir / split).mkdir(parents=True, exist_ok=True)
        mask_path = cache_dir / split / f"{name}_{params_str}.npy"
        
        if mask_path.exists():
            mask = np.load(mask_path)
        else:
            n_steps = dataset.n_steps
            match split:
                case "full":
                    shape = dataset.shape
                case "train":
                    n_steps = int(0.7 * n_steps)
                    shape = (n_steps, dataset.n_nodes, dataset.n_channels)
                case "val":
                    n_steps = int(0.1 * n_steps)
                    shape = (n_steps, dataset.n_nodes, dataset.n_channels)
                case "test":
                    n_steps = n_steps - int(0.7 * n_steps) - int(0.1 * n_steps)
                    shape = (n_steps, dataset.n_nodes, dataset.n_channels)
                case _:
                    raise ValueError(f"Invalid split: {split}")
            mask_generator = create_missing_pattern(name)
            mask = mask_generator(shape, **params)
            if save_mask:
                np.save(mask_path, mask)
        return mask
    
    patterns = mask_config.patterns
    if split in ["train", "val"]:
        patterns = patterns["train"]
    else:
        patterns = patterns[split]
    cache_dir = Path(mask_config.cache_dir)
    
    if not isinstance(patterns, list):
        name = patterns.name
        params = patterns.params
        mask = load_or_create_mask(name, params, split)
    else:
        mask = 1
        for pattern in patterns:
            name = pattern.name
            params = pattern.params
            mask *= load_or_create_mask(name, params, split)

    return mask
