import torch
import pandas as pd
import numpy as np

from emdiff.datasets._base import BaseDataset
from emdiff.datasets._registry import register_dataset


@register_dataset("madridspeed")
class MadridSpeed(BaseDataset):
    """
    Dataset information:
        + Time steps: 35040
        + Nodes: 224
        + Channels: 1
        + Time interval: 15 minutes
        + Missing values: 2.31%
    """
    time_interval = 15
    
    def __init__(self, root: str):
        super().__init__(root)
        self.df, original_mask, self.edge_index = self.load_data()
        self.target = torch.tensor(self.df.values).float().unsqueeze(-1)
        self.original_mask = torch.from_numpy(original_mask).unsqueeze(-1)
        self.process_datetime()

    def load_data(self):
        df = pd.read_hdf(self.root / "madrid_speed.h5")
        df = df.fillna(0.0)
        original_mask = (df.values > 0.0).astype("uint8")

        adj = np.load(self.root / "madrid_dist.npy")
        adj_tensor = torch.tensor(adj)
        non_edge_mask = (adj_tensor != 0) & (adj_tensor != torch.inf)
        edge_index = non_edge_mask.nonzero().t().contiguous()
        return df, original_mask, edge_index

    def process_datetime(self):
        _n_daily_steps = self.n_daily_steps
        self.ith_day = np.arange(len(self.df)) // _n_daily_steps
        self.day_of_week = self.df.index.day_of_week.values
        self.time_of_day = np.arange(len(self.df)) % _n_daily_steps

    def __len__(self):
        return len(self.df)

    @property
    def n_steps(self):
        return self.target.size(0)

    @property
    def n_nodes(self):
        return self.target.size(1)

    @property
    def n_edges(self):
        return self.edge_index.size(1)

    @property
    def n_channels(self):
        return self.target.size(-1)

    @property
    def shape(self):
        return self.target.shape

    @property
    def patterns(self):
        return "t n f"
