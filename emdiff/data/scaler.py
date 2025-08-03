import torch
from abc import ABC, abstractmethod

from emdiff.utils.common import exists


__SCALER__ = {}


def register_scaler(name: str):
    def wrapper(cls):
        if __SCALER__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __SCALER__[name] = cls
        return cls

    return wrapper


def get_scaler(name: str, **kwargs):
    """Get scaler by name.
    - minmax: MinMaxScaler
    - standard: StandardScaler
    """
    if __SCALER__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined!")
    return __SCALER__[name](**kwargs)


class Scaler(ABC):
    def __init__(self) -> None:
        self._is_fitted = False
    
    @property
    def is_fitted(self):
        return self._is_fitted


@register_scaler("minmax")
class MinMaxScaler(Scaler):
    def __init__(self, feature_range=(-1, 1), val_range=None, dims=None):
        super().__init__()
        self.feature_range = feature_range
        self.dims = dims
        if exists(val_range):
            self.min_val, self.max_val = val_range
        else:
            self.min_val = None
            self.max_val = None
        self.scale = None
        self.bias = None

    def fit_transform(self, x, mask=None):
        self.fit(x, mask)
        return self.transform(x)

    def fit(self, x, mask=None):
        if not (exists(self.min_val) and exists(self.max_val)):
            if not exists(mask):
                self.min_val = x.amin(dim=self.dims, keepdim=True)
                self.max_val = x.amax(dim=self.dims, keepdim=True)
            else:
                self.min_val = torch.where(mask.bool(), x, torch.inf).amin(
                    dim=self.dims, keepdim=True
                )
                self.max_val = torch.where(mask.bool(), x, -torch.inf).amax(
                    dim=self.dims, keepdim=True
                )
        
        ptp_val = self.max_val - self.min_val
        self.scale = (self.feature_range[1] - self.feature_range[0]) / (ptp_val + 1e-8)
        self.bias = self.feature_range[0] - self.min_val * self.scale
        self._is_fitted = True

    def transform(self, x):
        if not self.is_fitted:
            raise ValueError("MinMaxScaler is not fitted yet.")
        return x * self.scale + self.bias

    def inverse_transform(self, x):
        if not self.is_fitted:
            raise ValueError("MinMaxScaler is not fitted yet.")
        return (x - self.bias) / self.scale
    
    def __repr__(self) -> str:
        if not self.is_fitted:
            return f"MinMaxScaler(feature_range={self.feature_range})"
        return (
            f"MinMaxScaler(feature_range={self.feature_range}, min_val={self.min_val}, "
            f"max_val={self.max_val}, scale={self.scale}, bias={self.bias})"
        )


@register_scaler("standard")
class StandardScaler(Scaler):
    def __init__(self, dims=None):
        super().__init__()
        self.dims = dims
        self.mean = None
        self.std = None

    def fit_transform(self, x, mask=None):
        self.fit(x, mask)
        return self.transform(x)

    def fit(self, x, mask=None):
        if not exists(mask):
            self.mean = x.mean(dim=self.dims, keepdim=True)
            self.std = x.std(dim=self.dims, keepdim=True)
        else:
            x = torch.where(mask.bool(), x, torch.nan)
            self.mean = torch.nanmean(x, dim=self.dims, keepdim=True)
            self.std = (x - self.mean).square().nanmean(dim=self.dims, keepdim=True).sqrt()
        self.std = self.zeros_to_one_(self.std)
        self._is_fitted = True

    def transform(self, x):
        if not self.is_fitted:
            raise ValueError("StandardScaler is not fitted yet.")
        return (x - self.mean) / (self.std + 1e-8)

    def inverse_transform(self, x):
        if not self.is_fitted:
            raise ValueError("StandardScaler is not fitted yet.")
        return x * self.std + self.mean
    
    def __repr__(self) -> str:
        if not self.is_fitted:
            return "StandardScaler()"
        return f"StandardScaler(mean={self.mean}, std={self.std})"
    
    @staticmethod
    def zeros_to_one_(scale):
        """Set to 1 scales of near constant features, detected by identifying
        scales close to machine precision, in place.
        Adapted from :class:`sklearn.preprocessing._data._handle_zeros_in_scale`
        """
        eps = 10 * torch.finfo(scale.dtype).eps
        zeros = torch.isclose(scale, torch.zeros_like(scale), atol=eps, rtol=eps)
        scale[zeros] = 1.0
        return scale
