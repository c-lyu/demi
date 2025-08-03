from pathlib import Path
from abc import ABC, abstractmethod


class BaseDataset(ABC):
    def __init__(self, root: str):
        self.root = Path(root)

    @abstractmethod
    def load_data(self):
        pass

    @property
    def n_daily_steps(self):
        return 24 * 60 // self.time_interval
