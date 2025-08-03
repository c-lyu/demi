import torch
from einops import rearrange

from emdiff.tensor import get_tensor_completion_method
from emdiff.utils.common import exists


def reshape_to_3d(matrix_2d, interval_minutes=5):
    """
    Reshape a 2D matrix into a 3D tensor based on specified time intervals.

    Parameters
    ----------
    matrix_2d : torch.Tensor
        A 2D tensor representing the input data with shape (num_time, num_node).
    interval_minutes : int, optional
        The time interval in minutes for reshaping. Default is 5.

    Returns
    -------
    torch.Tensor
        A 3D tensor with shape (d, intervals_per_day, num_node), where d is the number of full days
        plus one additional day if there are remaining intervals.
    """
    num_time, num_node = matrix_2d.shape
    
    intervals_per_day = 24 * 60 // interval_minutes
    
    num_full_days = num_time // intervals_per_day
    remaining_intervals = num_time % intervals_per_day
    
    if num_full_days == 0:
        tensor_3d = torch.zeros((1, intervals_per_day, num_node), device=matrix_2d.device)
        tensor_3d[0, :remaining_intervals] = matrix_2d
        return tensor_3d
    
    elif remaining_intervals == 0:
        return rearrange(matrix_2d, "(d t) n -> d t n", d=num_full_days)
    
    else:
        tensor_3d = torch.zeros((num_full_days + 1, intervals_per_day, num_node), device=matrix_2d.device)
        tensor_3d[:num_full_days] = rearrange(matrix_2d[:num_full_days * intervals_per_day], "(d t) n -> d t n", d=num_full_days)        
        tensor_3d[-1, :remaining_intervals] = matrix_2d[num_full_days * intervals_per_day:]
        return tensor_3d


def tensor_completion(
    dataset,
    algorithm="lrtc_tnn",
    algorithm_kwargs=None,
    clip=None,
    train_mask=None,
    eval_mask=None,
    exact_output=False,
    device="cpu"
):
    """
    Perform tensor completion on the given dataset using the specified algorithm.

    Parameters
    ----------
    dataset : object
        An object containing the original mask, sparse matrix, and target matrix.
    algorithm : str, optional
        The algorithm to use for tensor completion. Default is "lrtc_tnn".
    algorithm_kwargs : dict, optional
        Additional keyword arguments for the completion algorithm.
    clip : tuple, optional
        A tuple (min, max) to clip the output matrix values. If None, no clipping is applied.
    device : str
        The device to perform computations on (e.g., "cpu" or "cuda").

    Returns
    -------
    torch.Tensor
        The completed matrix after tensor completion.
    """
    train_mask = train_mask.squeeze(-1)
    if exists(eval_mask):
        eval_mask = eval_mask.squeeze(-1)
    dense_matrix = dataset.original_target.squeeze(-1)
    sparse_matrix = dense_matrix * train_mask
    
    time_interval = dataset.loaded_dataset.time_interval
    dense_tensor = reshape_to_3d(dense_matrix, time_interval).to(device)
    sparse_tensor = reshape_to_3d(sparse_matrix, time_interval).to(device)
    train_mask_tensor = reshape_to_3d(train_mask, time_interval).to(device)
    if exists(eval_mask):
        eval_mask_tensor = reshape_to_3d(eval_mask, time_interval).to(device)
    else:
        eval_mask_tensor = None
    # shape: (day time node)
    
    completer = get_tensor_completion_method(algorithm)
    
    tensor_hat = completer(
        dense_tensor,
        sparse_tensor,
        train_mask=train_mask_tensor,
        eval_mask=eval_mask_tensor,
        evaluate=True,
        exact_output=exact_output,
        device=device,
        **algorithm_kwargs
    )
    
    matrix_hat = rearrange(tensor_hat, "d t n -> (d t) n")
    matrix_hat = matrix_hat[:dense_matrix.size(0)].unsqueeze(-1)
    
    if clip is not None:
        matrix_hat = torch.clamp(matrix_hat, min=clip[0], max=clip[1])
    
    return matrix_hat.detach().to("cpu")
