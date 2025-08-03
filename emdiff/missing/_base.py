import numpy as np
from abc import ABC, abstractmethod


class MissingPattern(ABC):
    @staticmethod
    @abstractmethod
    def generate(
        shape,
        *args,
        **kwargs,
    ) -> np.ndarray:
        raise NotImplementedError
    
    def __call__(self, *args, **kwargs) -> np.ndarray:
        return self.generate(*args, **kwargs)
