from typing import Union, Literal, Dict

import torch
import torch.nn as nn


def normalize(data, s=0.95):
    scaling = torch.quantile(data.abs(), s)
    return data * scaling


def dynamic_thresholding(data, s=0.95):
    data = normalize(data, s=s)
    return torch.clip(data, -1.0, 1.0)


def mean_flat(tensor):
    """
    Take the mean over all non-batch dimensions.
    """
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


def count_parameters(
    model: nn.Module,
    unit: Union[Literal["B"], Literal["M"], Literal["K"], Literal[None]] = "M",
    include_non_trainable: bool = False
) -> float:
    """
    Count the number of parameters in a PyTorch model.
    
    Args:
        model: A PyTorch neural network model (nn.Module)
        unit: The unit to return the count in:
            - "B": billions
            - "M": millions (default)
            - "K": thousands
            - None: raw count
        include_non_trainable: If True, includes parameters with requires_grad=False
            in the count (default: False)
    
    Returns:
        float: The number of parameters in the specified unit
        
    Raises:
        ValueError: If an invalid unit is provided
        TypeError: If the input is not a PyTorch model
        
    Examples:
        >>> model = nn.Sequential(nn.Linear(10, 20), nn.ReLU())
        >>> count_parameters(model, unit="K")
        0.22  # 220 parameters
        >>> count_parameters(model, unit="M")
        0.00022  # 220 parameters in millions
    """
    # Input validation
    if not isinstance(model, nn.Module):
        raise TypeError("Input must be a PyTorch nn.Module")
    
    if unit not in ["B", "M", "K", None]:
        raise ValueError("Unit must be one of: 'B', 'M', 'K', or None")
    
    # Count parameters
    if include_non_trainable:
        total = sum(p.numel() for p in model.parameters())
    else:
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Convert to requested unit
    match unit:
        case "B":
            return total / 1e9
        case "M":
            return total / 1e6
        case "K":
            return total / 1e3
        case None:
            return float(total)  # Convert to float for consistency


def parameter_summary(
    model: nn.Module, 
    return_dict: bool = False
) -> Union[str, Dict[str, float]]:
    """
    Generate a detailed summary of model parameters.
    
    Args:
        model: A PyTorch neural network model (nn.Module)
        return_dict: If True, returns a dictionary with raw values.
                    If False, returns a formatted string (default: False)
        
    Returns:
        Union[str, Dict[str, float]]: Either a formatted string summary or a dictionary 
        containing:
            - total_params: Total number of parameters
            - trainable_params: Number of trainable parameters
            - non_trainable_params: Number of frozen parameters
            - param_size_mb: Approximate memory usage of parameters in MB
            
    Examples:
        >>> model = nn.Sequential(nn.Linear(10, 20), nn.ReLU())
        >>> print(parameter_summary(model))
        Model Parameter Summary:
        ----------------------
        Total Parameters:      220
        Trainable Parameters:  220 (100.0%)
        Frozen Parameters:     0 (0.0%)
        Model Size:           0.001 MB
        
        >>> parameter_summary(model, return_dict=True)
        {
            'total_params': 220.0,
            'trainable_params': 220.0,
            'non_trainable_params': 0.0,
            'param_size_mb': 0.00084
        }
    """
    trainable = count_parameters(model, unit=None)
    total = count_parameters(model, unit=None, include_non_trainable=True)
    non_trainable = total - trainable
    param_size_mb = total * 4 / (1024 * 1024)  # Assuming float32 (4 bytes)
    
    if return_dict:
        return {
            "total_params": total,
            "trainable_params": trainable,
            "non_trainable_params": non_trainable,
            "param_size_mb": param_size_mb
        }
    
    # Calculate percentages for the string output
    trainable_pct = (trainable / total * 100) if total > 0 else 0
    frozen_pct = (non_trainable / total * 100) if total > 0 else 0
    
    # Format numbers with appropriate units and decimal places
    def format_count(count: float) -> str:
        if count >= 1e9:
            return f"{count/1e9:.2f}B"
        elif count >= 1e6:
            return f"{count/1e6:.2f}M"
        elif count >= 1e3:
            return f"{count/1e3:.2f}K"
        else:
            return f"{int(count)}"
    
    summary = [
        "Model Parameter Summary:",
        "----------------------",
        f"Total Parameters:      {format_count(total)}",
        f"Trainable Parameters:  {format_count(trainable)} ({trainable_pct:.1f}%)",
        f"Frozen Parameters:     {format_count(non_trainable)} ({frozen_pct:.1f}%)",
        f"Model Size:           {param_size_mb:.3f} MB",
    ]
    
    return "\n".join(summary)
