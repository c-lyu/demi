import torch
from abc import ABC


class BaseNetwork(ABC, torch.nn.Module):
    def __init__(
        self,
        in_size: int,
        n_nodes: int,
        window: int,
        exog_size: int = 0,
        learned_var: bool = False,
    ):
        super().__init__()

        self.in_size = in_size
        self.n_nodes = n_nodes
        self.window = window
        self.out_size = in_size * 2 if learned_var else in_size
        self.exog_size = exog_size
        self.learned_var = learned_var

        self.in_steps = window
        self.out_steps = window
