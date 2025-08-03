import math
import numpy as np
from einops import repeat

from emdiff.utils.common import default
from emdiff.missing._base import MissingPattern
from emdiff.missing._registry import register_missing


def random_select_start_indices(
    node_idx,
    step_idx,
    hit_rate,
    n_steps,
    n_nodes,
) -> np.ndarray:
    all_node_indices = default(node_idx, list(range(n_nodes)))
    all_node_start_indices = [i * n_steps for i in all_node_indices]

    if hit_rate > 1:
        print(f"hit_rate={hit_rate} > 1")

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
    return selected_start_indices


def _block_missing(
    shape,
    p: float,
    block_len: int,
    node_idx: list = None,
    step_idx: list = None,
) -> np.ndarray:
    n_steps, n_nodes = shape
    hit_rate = p * n_steps / block_len
    start_indices = random_select_start_indices(
        node_idx, step_idx,
        hit_rate, n_steps, n_nodes
    )

    mask = np.ones(n_steps * n_nodes)
    for idx in start_indices:
        mask[idx : idx + block_len] = 0
    mask = mask.reshape(n_nodes, n_steps).T

    return mask.astype("uint8")


@register_missing("block")
class BlockMissing(MissingPattern):
    @staticmethod
    def generate(
        shape,
        p: float,
        block_len: int,
        node_idx: list = None,
        step_idx: list = None,
    ) -> np.ndarray:
        """Create subsequence missing data.

        Parameters
        ----------
        shape :
            Shape of the input data.

        p :
            The probability that values may be masked as missing completely at random.

        block_len :
            The length of missing block.

        node_idx :
            The indices of nodes for missing sequences to be corrupted.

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

        assert 0 < p <= 1, f"p must be in range (0, 1), but got {p}"
        assert isinstance(
            block_len, int
        ), f"`block_len` must be type of int, but got {type(block_len)}"
        assert block_len <= n_steps, f"`block_len` must be <= {n_steps}, but got {block_len}"

        if node_idx is not None:
            assert isinstance(
                node_idx, list
            ), f"`node_idx` must be type of list, but got {type(node_idx)}"

            assert (
                max(node_idx) <= n_nodes
            ), f"values in `node_idx` must be <= {n_nodes}, but got {max(node_idx)}"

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

        mask = _block_missing(
            shape=(n_steps, n_nodes),
            p=p,
            block_len=block_len,
            node_idx=node_idx,
            step_idx=step_idx,
        )
        
        if len(shape) == 3:
            mask = repeat(mask, 't n -> t n f', f=n_features)

        return mask


