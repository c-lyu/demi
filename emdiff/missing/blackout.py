import math
import numpy as np
from einops import repeat

from emdiff.missing._base import MissingPattern
from emdiff.missing._registry import register_missing
from emdiff.utils.common import default


def random_select_start_indices(
    block_width,
    node_idx,
    step_idx,
    hit_rate,
    n_steps,
) -> np.ndarray:
    all_node_indices = node_idx

    if hit_rate > 1:
        print(f"hit_rate={hit_rate} > 1")

    all_node_start_indices = [i * n_steps for i in all_node_indices]
    selected_node_start_indices = np.random.choice(
        all_node_start_indices,
        math.ceil(len(all_node_start_indices) * hit_rate),
        replace=hit_rate > 1,
    )
    selected_node_start_indices = np.asarray(selected_node_start_indices)

    step_shift = np.random.choice(
        step_idx,
        len(selected_node_start_indices),
    )
    step_shift = np.asarray(step_shift)

    selected_start_indices = selected_node_start_indices + step_shift
    selected_start_indices = [
        i + j * n_steps for i in selected_start_indices for j in range(block_width)
    ]
    return np.asarray(selected_start_indices)


def _blackout_missing(
    shape,
    factor: float,
    block_len: int,
    block_width: int,
    node_idx: list = None,
    step_idx: list = None,
) -> np.ndarray:
    n_steps, n_nodes = shape
    hit_rate = factor * n_steps * n_nodes / (block_len * block_width)
    start_indices = random_select_start_indices(
        block_width, node_idx, step_idx,
        hit_rate, n_steps
    )

    mask = np.ones(n_steps * n_nodes)
    for idx in start_indices:
        mask[idx : idx + block_len] = 0
    mask = mask.reshape(n_nodes, n_steps).T

    return mask.astype("uint8")


@register_missing("blackout")
class BlackoutMissing(MissingPattern):
    @staticmethod
    def generate(
        shape,
        factor: float,
        block_len: int,
        block_width: int = None,
        node_idx: list = None,
        step_idx: list = None,
    ) -> np.ndarray:
        """Create black-out missing data.

        Parameters
        ----------
        shape :
            Shape of the input data.

        factor :
            The actual missing rate of blackout_missing is hard to be strictly controlled.
            Hence, we use ``factor`` to help adjust the final missing rate.

        block_len :
            The length of the mask block.

        block_width :
            The width of the mask block.

        node_idx :
            The indices of nodes for missing block to star with.

        step_idx :
            The indices of steps for a missing block to start with.

        Returns
        -------
        mask :
            A mask with the same shape as the input data.
            The mask is a boolean array with True indicating missing values and False indicating observed

        """
        if len(shape) == 2:
            n_steps, n_nodes = shape
        elif len(shape) == 3:
            n_steps, n_nodes, n_features = shape
        else:
            raise ValueError(f"Invalid shape: {shape}, must be 2D or 3D")

        assert isinstance(
            block_len, int
        ), f"`block_len` must be type of int, but got {type(block_len)}"
        assert block_len <= n_steps, f"`seq_len` must be <= {n_steps}, but got {block_len}"

        block_width = default(block_width, n_nodes)
        assert isinstance(
            block_width, int
        ), f"`block_width` must be type of int, but got {type(block_width)}"
        assert (
            block_width <= n_nodes
        ), f"`block_width` must be <= {n_nodes}, but got {block_width}"

        if node_idx is not None:
            assert isinstance(
                node_idx, list
            ), f"`node_idx` must be type of list, but got {type(node_idx)}"

            assert (
                max(node_idx) <= n_nodes
            ), f"values in `node_idx` must be <= {n_nodes}, but got {max(node_idx)}"
        else:
            node_idx = list(range(n_nodes - block_width + 1))

        if step_idx is not None:
            assert isinstance(
                step_idx, list
            ), f"`step_idx` must be type of list, but got {type(step_idx)}"

            assert (
                max(step_idx) <= n_steps
            ), f"values in `step_idx` must be <= {n_steps}, but got {max(step_idx)}"
            assert (
                n_steps - max(step_idx) >= block_len
            ), f"n_steps - max(step_idx) must be >= block_len, but got {n_steps - max(step_idx)}"
        else:
            step_idx = list(range(n_steps - block_len + 1))

        mask = _blackout_missing(
            shape=(n_steps, n_nodes),
            factor=factor,
            block_len=block_len,
            block_width=block_width,
            node_idx=node_idx,
            step_idx=step_idx,
        )
        
        if len(shape) == 3:
            mask = repeat(mask, 't n -> t n f', f=n_features)

        return mask
