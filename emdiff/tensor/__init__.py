import torch
from torch import Tensor

from .lrtc_tnn import lrtc_tnn
from .halrtc import halrtc


__TENSOR_COMPLETION_METHOD__ = {}


def register_tensor_completion_method(name):
    def wrapper(cls):
        if __TENSOR_COMPLETION_METHOD__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __TENSOR_COMPLETION_METHOD__[name] = cls
        return cls
    
    return wrapper
    

def get_tensor_completion_method(name, *args, **kwargs):
    """Get tensor completion method by name.
    Tensor completion methods:
    - lrtc_tnn: Low-Rank Tensor Completion with Truncated Nuclear Norm
    """
    if __TENSOR_COMPLETION_METHOD__.get(name, None) is None:
        raise NameError(f"Name {name} is not registered!")
    return __TENSOR_COMPLETION_METHOD__[name](*args, **kwargs)


@register_tensor_completion_method("lrtc_tnn")
class LRTC_TNN:
    name = "lrtc_tnn"
    
    def __str__(self):
        return "LRTC-TNN Completor"
    
    def __call__(self, 
        dense_tensor : Tensor,
        sparse_tensor : Tensor,
        alpha : Tensor = torch.full((3,), 1 / 3),
        rho : float = 1e-5,
        theta : float = 0.2,
        epsilon : float = 1e-4,
        max_iter : int = 100,
        init_mean : bool = False,
        train_mask : Tensor = None,
        eval_mask : Tensor = None,
        evaluate : bool = False,
        exact_output: bool = False,
        disable_progress : bool = False,
        device : str | torch.device = "cpu"
    ):
        return lrtc_tnn(
            dense_tensor=dense_tensor,
            sparse_tensor=sparse_tensor,
            alpha=alpha,
            rho=rho,
            theta=theta,
            epsilon=epsilon,
            max_iter=max_iter,
            init_mean=init_mean,
            train_mask=train_mask,
            eval_mask=eval_mask,
            evaluate=evaluate,
            exact_output=exact_output,
            disable_progress=disable_progress,
            device=device
        )


@register_tensor_completion_method("lstc")
class LSTC:
    name = "lstc"
    
    def __str__(self):
        return "LSTC Completor"
    
    def __call__(self, 
        dense_tensor : Tensor,
        sparse_tensor : Tensor,
        rho0 : float = 1e-5,
        lambda0 : float = 0.0,
        epsilon : float = 1e-4,
        max_iter : int = 100,
        transform : str = "unitary",
        train_mask : Tensor = None,
        eval_mask : Tensor = None,
        evaluate : bool = False,
        exact_output: bool = False,
        disable_progress : bool = False,
        device : str | torch.device = "cpu"
    ):
        return lstc(
            dense_tensor=dense_tensor,
            sparse_tensor=sparse_tensor,
            rho0=rho0,
            lambda0=lambda0,
            epsilon=epsilon,
            max_iter=max_iter,
            transform=transform,
            train_mask=train_mask,
            eval_mask=eval_mask,
            evaluate=evaluate,
            exact_output=exact_output,
            disable_progress=disable_progress,
            device=device
        )


@register_tensor_completion_method("halrtc")
class HaLRTC:
    name = "halrtc"
    
    def __str__(self):
        return "HaLRTC Completor"
    
    def __call__(self, 
        dense_tensor : Tensor,
        sparse_tensor : Tensor,
        alpha : Tensor = torch.full((3,), 1 / 3),
        rho : float = 1e-5,
        epsilon : float = 1e-4,
        max_iter : int = 100,
        train_mask : Tensor = None,
        eval_mask : Tensor = None,
        evaluate : bool = False,
        exact_output: bool = False,
        disable_progress : bool = False,
        device : str | torch.device = "cpu"
    ):
        return halrtc(
            dense_tensor=dense_tensor,
            sparse_tensor=sparse_tensor,
            alpha=alpha,
            rho=rho,
            epsilon=epsilon,
            max_iter=max_iter,
            train_mask=train_mask,
            eval_mask=eval_mask,
            evaluate=evaluate,
            exact_output=exact_output,
            disable_progress=disable_progress,
            device=device
        )
