import torch
from torch.utils.data import Dataset
import numpy as np

from emdiff.data.scaler import Scaler, get_scaler
from emdiff.datasets._base import BaseDataset
from emdiff.utils.common import default, exists


def _extract_temporal_features(
    loaded_dataset,
    use_ithday: bool,
    use_dayofweek: bool,
    use_timeofday: bool,
    use_temporal_v2: bool = True
):
    features = []
    
    if use_temporal_v2:
        time = torch.arange(loaded_dataset.n_steps).float()
        time_interval = loaded_dataset.time_interval
        time = time * time_interval  # Convert to minutes
        
        if use_ithday:
            total_unit = time.max()  # minutes
            features.extend([
                torch.sin(time * 2 * np.pi / total_unit),
                torch.cos(time * 2 * np.pi / total_unit)
            ])
        if use_dayofweek:
            week_unit = 7 * 24 * 60  # minutes
            features.extend([
                torch.sin(time * 2 * np.pi / week_unit),
                torch.cos(time * 2 * np.pi / week_unit)
            ])
        if use_timeofday:
            day_unit = 24 * 60  # minutes
            features.extend([
                torch.sin(time * 2 * np.pi / day_unit),
                torch.cos(time * 2 * np.pi / day_unit)
            ])
    
    else:
        if use_ithday:
            ith_day = torch.tensor(loaded_dataset.ith_day).float()
            ith_day /= ith_day.max()
            features.extend([
                torch.sin(ith_day * 2 * np.pi),
                torch.cos(ith_day * 2 * np.pi)
            ])
        if use_dayofweek:
            day_of_week = torch.tensor(loaded_dataset.day_of_week).float()
            day_of_week /= 6.0
            features.extend([
                torch.sin(day_of_week * 2 * np.pi),
                torch.cos(day_of_week * 2 * np.pi)
            ])
        if use_timeofday:
            time_of_day = torch.tensor(loaded_dataset.time_of_day).float()
            time_of_day /= time_of_day.max()
            features.extend([
                torch.sin(time_of_day * 2 * np.pi),
                torch.cos(time_of_day * 2 * np.pi)
            ])
    
    return features


class MissingRateMixin:
    @property
    def original_missing_rate(self):
        mask = self.original_mask
        obs_rate = mask.sum() / mask.numel()
        return 1 - obs_rate
    
    @property
    def missing_rate(self):
        mask = self.mask
        obs_rate = mask.sum() / mask.numel()
        return 1 - obs_rate


class TrafficDataset(Dataset, MissingRateMixin):
    """
    Dataset for traffic prediction.

    Parameters
    ----------
    loaded_dataset : BaseDataset
        An instance of BaseDataset.
    mask : np.ndarray
        A 2D array of shape (in_steps, n_nodes) indicating missing values.
    window : int
        The number of time steps to predict.

    Items
    -----
    data : torch.Tensor
        Shape (in_steps, n_nodes, n_channels).
    u : torch.Tensor
        Shape (in_steps, exog_size).
    mask : torch.Tensor
        Shape (in_steps, n_nodes).
    """
    def __init__(
        self,
        loaded_dataset: BaseDataset,
        mask: np.ndarray,
        window: int = 24,
        use_ithday: bool = False,
        use_dayofweek: bool = True,
        use_timeofday: bool = True,
        use_temporal_v2: bool = True,
        scaler: Scaler | str | None = None,
        scaler_kwargs: dict | None = None,
        scaler_mask: bool = False,
        use_context: bool = False
    ):
        super().__init__()
        self.loaded_dataset = loaded_dataset
        self.original_target = loaded_dataset.target
        self.use_context = use_context
        
        self.original_mask = loaded_dataset.original_mask
        self.edge_index = loaded_dataset.edge_index
        self.artificial_mask = torch.from_numpy(mask)
        self.mask = self.artificial_mask * self.original_mask

        self.window = window
        self._indices = torch.arange(self.n_steps - window + 1)
        
        self._preprocess_target(
            scaler,
            scaler_kwargs,
            scaler_mask
        )
        self._preprocess_temporal_embedding(
            use_ithday,
            use_dayofweek,
            use_timeofday,
            use_temporal_v2
        )

    @property
    def n_steps(self):
        return self.original_target.size(0)
        
    @property
    def n_nodes(self):
        return self.loaded_dataset.n_nodes
    
    @property
    def n_edges(self):
        return self.loaded_dataset.n_edges

    @property
    def n_channels(self):
        return self.loaded_dataset.n_channels
    
    @property
    def shape(self):
        return self.loaded_dataset.shape
    
    @property
    def patterns(self):
        return self.loaded_dataset.patterns
    
    @property
    def n_samples(self):
        return len(self._indices)
    
    @property
    def exog_size(self):
        return self.temporal_emb.size(1)
    
    @property
    def dt_index(self):
        return self.loaded_dataset.df.index

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        indices = self._indices[idx]
        data_slice = slice(indices, indices + self.window)
        data = self.target[data_slice]
        u = self.temporal_emb[data_slice]
        mask = self.mask[data_slice]
        
        if self.use_context:
            # Previous window context
            prev_window_start = max(0, indices - self.window)
            prev_window_slice = slice(prev_window_start, indices)
            prev_window_data = self.target[prev_window_slice]
            prev_window_mask = self.mask[prev_window_slice]
            
            # Previous day context (same window)
            n_daily_steps = self.loaded_dataset.n_daily_steps
            prev_day_start = max(0, indices - n_daily_steps)
            prev_day_slice = slice(prev_day_start, prev_day_start + self.window)
            prev_day_data = self.target[prev_day_slice]
            prev_day_mask = self.mask[prev_day_slice]
            
            # Pad if needed
            if prev_window_start == 0:
                pad_size = self.window - prev_window_data.size(0)
                prev_window_data = torch.cat([
                    torch.zeros(pad_size, *prev_window_data.shape[1:]), 
                    prev_window_data
                ])
                prev_window_mask = torch.cat([
                    torch.zeros(pad_size, *prev_window_mask.shape[1:], dtype=torch.bool),
                    prev_window_mask
                ])
            
            if prev_day_start == 0:
                pad_size = self.window - prev_day_data.size(0) 
                prev_day_data = torch.cat([
                    torch.zeros(pad_size, *prev_day_data.shape[1:]),
                    prev_day_data
                ])
                prev_day_mask = torch.cat([
                    torch.zeros(pad_size, *prev_day_mask.shape[1:], dtype=torch.bool),
                    prev_day_mask
                ])
                
            return data, u, mask, prev_window_data * prev_window_mask, prev_day_data * prev_day_mask

        else:
            return data, u, mask
    
    def _preprocess_target(self, scaler=None, scaler_kwargs=None, scaler_mask=False):
        if isinstance(scaler, str):
            scaler_kwargs = default(scaler_kwargs, {})
            self.scaler = get_scaler(scaler, **scaler_kwargs)
            if scaler_mask:
                self.target = self.scaler.fit_transform(self.original_target, self.mask)
            else:
                self.target = self.scaler.fit_transform(self.original_target)
        elif exists(scaler):
            self.scaler = scaler
            self.target = self.scaler.transform(self.original_target)
        else:
            scaler_kwargs = default(scaler_kwargs, {})
            self.scaler = get_scaler("minmax", **scaler_kwargs)
            if scaler_mask:
                self.target = self.scaler.fit_transform(self.original_target, self.mask)
            else:
                self.target = self.scaler.fit_transform(self.original_target)

    def _preprocess_temporal_embedding(
        self,
        use_ithday: bool,
        use_dayofweek: bool,
        use_timeofday: bool,
        use_temporal_v2: bool
    ):
        features = _extract_temporal_features(
            self.loaded_dataset,
            use_ithday,
            use_dayofweek,
            use_timeofday,
            use_temporal_v2
        )
        self.temporal_emb = torch.stack(features, dim=1).float()


class SplitTrafficDataset(Dataset, MissingRateMixin):
    """
    Dataset for traffic prediction with train/val/test splits.

    Parameters
    ----------
    loaded_dataset : BaseDataset
        An instance of BaseDataset.
    mask : np.ndarray
        A 2D array of shape (in_steps, n_nodes) indicating missing values.
    window : int
        The number of time steps to predict.
    split : str or None
        The split to use: "train", "val", "test" or None.

    Items
    -----
    data : torch.Tensor
        Shape (in_steps, n_nodes, n_channels).
    u : torch.Tensor
        Shape (in_steps, exog_size).
    mask : torch.Tensor
        Shape (in_steps, n_nodes).
    """
    def __init__(
        self,
        loaded_dataset: BaseDataset,
        mask: np.ndarray | None = None,
        split_mask: np.ndarray | None = None,
        window: int = 24,
        split: str | None = None,
        use_ithday: bool = False,
        use_dayofweek: bool = True,
        use_timeofday: bool = True,
        use_temporal_v2: bool = True,
        scaler: Scaler | str | None = None,
        scaler_kwargs: dict | None = None,
        scaler_mask: bool = False,
        use_context: bool = False
    ):
        super().__init__()
        assert split in ["train", "val", "test", None], f"Unknown split: {split}"
        self.loaded_dataset = loaded_dataset
        self.split = split
        self.window = window
        self.use_context = use_context
        self._create_split_indices()
        
        self.full_original_target = loaded_dataset.target
        self.full_original_mask = loaded_dataset.original_mask
        self.edge_index = loaded_dataset.edge_index
        if exists(mask):
            self.full_artificial_mask = torch.from_numpy(mask)
            self.full_mask = self.full_artificial_mask * self.full_original_mask
        elif exists(split_mask):
            self.full_artificial_mask = None
            self.full_mask = None
            self.artificial_mask = torch.from_numpy(split_mask)
        else:
            raise ValueError("Either mask or split_mask must be provided.")
        
        self._preprocess_temporal_embedding(
            use_ithday,
            use_dayofweek,
            use_timeofday,
            use_temporal_v2
        )
        self._extract_split_data()
        self._preprocess_target(
            scaler,
            scaler_kwargs,
            scaler_mask
        )
    
    @property
    def n_steps(self):
        return self.original_target.size(0)
    
    @property
    def n_nodes(self):
        return self.loaded_dataset.n_nodes
    
    @property
    def n_edges(self):
        return self.loaded_dataset.n_edges
    
    @property
    def n_channels(self):
        return self.loaded_dataset.n_channels
    
    @property
    def shape(self):
        return self.target.shape
    
    @property
    def patterns(self):
        return self.loaded_dataset.patterns
    
    @property
    def n_samples(self):
        return len(self._indices)
    
    @property
    def exog_size(self):
        return self.temporal_emb.size(1)
    
    @property
    def dt_index(self):
        return self._dt_index

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        indices = self._indices[idx]
        data_slice = slice(indices, indices + self.window)
        data = self.target[data_slice]
        u = self.temporal_emb[data_slice]
        mask = self.mask[data_slice]
        
        if self.use_context:
            # Previous window context
            prev_window_start = max(0, indices - self.window)
            prev_window_slice = slice(prev_window_start, indices)
            prev_window_data = self.target[prev_window_slice]
            prev_window_mask = self.mask[prev_window_slice]
            
            # Previous day context (same window)
            n_daily_steps = self.loaded_dataset.n_daily_steps
            prev_day_start = max(0, indices - n_daily_steps)
            prev_day_slice = slice(prev_day_start, prev_day_start + self.window)
            prev_day_data = self.target[prev_day_slice]
            prev_day_mask = self.mask[prev_day_slice]
            
            # Pad if needed
            if prev_window_start == 0:
                pad_size = self.window - prev_window_data.size(0)
                prev_window_data = torch.cat([
                    torch.zeros(pad_size, *prev_window_data.shape[1:]), 
                    prev_window_data
                ])
                prev_window_mask = torch.cat([
                    torch.zeros(pad_size, *prev_window_mask.shape[1:], dtype=torch.bool),
                    prev_window_mask
                ])
            
            if prev_day_start == 0:
                pad_size = self.window - prev_day_data.size(0) 
                prev_day_data = torch.cat([
                    torch.zeros(pad_size, *prev_day_data.shape[1:]),
                    prev_day_data
                ])
                prev_day_mask = torch.cat([
                    torch.zeros(pad_size, *prev_day_mask.shape[1:], dtype=torch.bool),
                    prev_day_mask
                ])
                
            return data, u, mask, prev_window_data * prev_window_mask, prev_day_data * prev_day_mask

        else:
            return data, u, mask

    def _create_split_indices(self):
        """Create indices for train/val/test splits."""
        full_n_steps = self.loaded_dataset.target.size(0)
        full_indices = torch.arange(full_n_steps)
        full_dt_index = self.loaded_dataset.df.index
        
        # Calculate split sizes
        train_size = int(0.7 * full_n_steps)
        val_size = int(0.1 * full_n_steps)

        # Set current indices based on split
        if self.split == "train":
            self._extracted_indices = full_indices[:train_size]
            self._dt_index = full_dt_index[:train_size]
            assert len(self._extracted_indices) == train_size
            self._indices = torch.arange(train_size - self.window + 1)
        elif self.split == "val":
            val_start = train_size
            self._extracted_indices = full_indices[val_start:val_start + val_size]
            self._dt_index = full_dt_index[val_start:val_start + val_size]
            assert len(self._extracted_indices) == val_size
            self._indices = torch.arange(val_size - self.window + 1)
        elif self.split == "test":
            test_start = train_size + val_size
            self._extracted_indices = full_indices[test_start:]
            self._dt_index = full_dt_index[test_start:]
            self._indices = torch.arange(len(self._extracted_indices) - self.window + 1)
        else:
            self._extracted_indices = full_indices
            self._dt_index = full_dt_index
            self._indices = torch.arange(full_n_steps - self.window + 1)

    def _preprocess_target(self, scaler=None, scaler_kwargs=None, scaler_mask=False):
        if isinstance(scaler, str):
            scaler_kwargs = default(scaler_kwargs, {})
            self.scaler = get_scaler(scaler, **scaler_kwargs)
            if scaler_mask:
                self.target = self.scaler.fit_transform(self.original_target, self.mask)
            else:
                self.target = self.scaler.fit_transform(self.original_target)
        elif exists(scaler):
            self.scaler = scaler
            self.target = self.scaler.transform(self.original_target)
        else:
            scaler_kwargs = default(scaler_kwargs, {})
            self.scaler = get_scaler("minmax", **scaler_kwargs)
            if scaler_mask:
                self.target = self.scaler.fit_transform(self.original_target, self.mask)
            else:
                self.target = self.scaler.fit_transform(self.original_target)

    def _preprocess_temporal_embedding(
        self,
        use_ithday: bool,
        use_dayofweek: bool,
        use_timeofday: bool,
        use_temporal_v2: bool
    ):
        features = _extract_temporal_features(
            self.loaded_dataset,
            use_ithday,
            use_dayofweek,
            use_timeofday,
            use_temporal_v2
        )
        self.full_temporal_emb = torch.stack(features, dim=1).float()

    def _extract_split_data(self):
        self.original_target = self.full_original_target[self._extracted_indices]
        self.original_mask = self.full_original_mask[self._extracted_indices]
        if exists(self.full_mask):
            self.artificial_mask = self.full_artificial_mask[self._extracted_indices]
            self.mask = self.full_mask[self._extracted_indices]
        else:
            assert self.artificial_mask.shape == self.original_target.shape, (
                f"Input split_mask shape {self.artificial_mask.shape} "
                f"does not match target shape {self.original_target.shape}"
            )
            self.mask = self.artificial_mask * self.original_mask
        self.temporal_emb = self.full_temporal_emb[self._extracted_indices]


class InitialGuessTrafficDataset(Dataset):
    """Dataset of initial guess target.

    Parameters
    ----------
    traffic_dataset : TrafficDataset
        An instance of TrafficDataset.
    initial_guess : {"mean", "zero", torch.Tensor, np.ndarray}
        The guessed target.
    scale_guess : bool
        Whether to scale the initial guess.

    Items
    -----
    guess : torch.Tensor
        Guessed data. Shape (in_steps, n_nodes, n_channels).
    u : torch.Tensor
        Shape (in_steps, exog_size).
    mask : torch.Tensor
        Shape (in_steps, n_nodes).
    prev_x : torch.Tensor (optional)
        Previous window context. Shape (window, n_nodes, n_channels).
    prev_day_x : torch.Tensor (optional)
        Previous day context. Shape (window, n_nodes, n_channels).
    data : torch.Tensor (optional)
        Original data. Shape (in_steps, n_nodes, n_channels).
    """
    def __init__(
        self,
        traffic_dataset: TrafficDataset | SplitTrafficDataset,
        initial_guess = "mean",
        scale_guess = True,
        return_truth: bool = False
    ):
        super().__init__()
        self.traffic_dataset = traffic_dataset
        self.use_context = traffic_dataset.use_context
        self.return_truth = return_truth
        
        for attr_name, attr_value in vars(traffic_dataset).items():
            setattr(self, attr_name, attr_value)
        
        for attr_name in dir(traffic_dataset):
            if not attr_name.startswith('_') and not hasattr(self, attr_name):
                attr_value = getattr(traffic_dataset, attr_name)
                if not callable(attr_value):
                    setattr(self, attr_name, attr_value)
        
        self._guess(initial_guess, scale_guess)
        
    def _guess(self, initial_guess, normalize_guess):
        if isinstance(initial_guess, str):
            if initial_guess == "mean":
                mean_target = self.traffic_dataset.target.mean(dim=0, keepdim=True)
                guess_target = mean_target.expand_as(self.traffic_dataset.target)
            elif initial_guess == "zero":
                guess_target = torch.zeros_like(self.traffic_dataset.target)
            else:
                raise ValueError(f"Unknown initial guess: {initial_guess}")
        
        else:
            if isinstance(initial_guess, torch.Tensor):
                guess_target = initial_guess
            
            elif isinstance(initial_guess, np.ndarray):
                guess_target = torch.from_numpy(initial_guess).float()
            
            else:
                raise ValueError(f"Unknown initial guess: {initial_guess}")
            
            if normalize_guess:
                guess_target = self.traffic_dataset.scaler.transform(guess_target)
        
        assert guess_target.size() == self.traffic_dataset.target.size(), (
            f"Initial guess shape {guess_target.size()} "
            f"does not match target shape {self.traffic_dataset.target.size()}"
        )
        self.guess_target = guess_target
    
    def __len__(self):
        return len(self.traffic_dataset)
    
    def __getitem__(self, idx):
        
        if self.use_context:
            data, u, mask, prev_x, prev_day_x = self.traffic_dataset[idx]
            
            indices = self.traffic_dataset._indices[idx]
            data_slice = slice(indices, indices + self.window)
            guess = self.guess_target[data_slice]

            if self.return_truth:
                return guess, u, mask, prev_x, prev_day_x, data
            else:
                return guess, u, mask, prev_x, prev_day_x

        else:
            data, u, mask = self.traffic_dataset[idx]
            
            indices = self.traffic_dataset._indices[idx]
            data_slice = slice(indices, indices + self.window)
            guess = self.guess_target[data_slice]
            
            if self.return_truth:
                return guess, u, mask, data
            else:
                return guess, u, mask
