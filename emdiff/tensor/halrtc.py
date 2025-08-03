import torch
from torch import Tensor
from tqdm import tqdm

from emdiff.utils.common import exists
from emdiff.utils.metrics import calc_mae, calc_rmse, calc_mre, calc_mape


def ten2mat(tensor, mode):
    return tensor.transpose(mode, 0).reshape(tensor.shape[mode], -1)


def mat2ten(mat, tensor_size, mode):
    index = list(range(len(tensor_size)))
    index[0], index[mode] = index[mode], index[0]
    return mat.reshape(*[tensor_size[i] for i in index]).transpose(0, mode)


def svt(mat, tau):
    u, s, vh = torch.linalg.svd(mat, full_matrices=False)
    vec = s - tau
    vec[vec < 0] = 0
    return u @ torch.diag(vec) @ vh


@torch.no_grad()
def halrtc(
    dense_tensor : Tensor,
    sparse_tensor : Tensor,
    alpha : Tensor = torch.full((3,), 1 / 3),
    rho : float = 1e-4,
    epsilon : float = 1e-4,
    max_iter : int = 100,
    train_mask : Tensor = None,
    eval_mask : Tensor = None,
    evaluate : bool = False,
    exact_output: bool = False,
    disable_progress : bool = False,
    device : str | torch.device = "cpu"
):
    """Hihg Accuracy Low-Rank Tensor Completion, HaLRTC."""
    dense_tensor = dense_tensor.to(device)
    sparse_tensor = sparse_tensor.to(device)
    alpha = alpha.to(device)
    pos_missing = torch.where(train_mask == 0)
    
    dim = torch.tensor(sparse_tensor.shape)
    
    X = torch.zeros((len(dim), *dim), device=device)
    T = torch.zeros((len(dim), *dim), device=device)
    M = sparse_tensor.clone()
    last_tensor = sparse_tensor.clone()
    
    pbar = tqdm(range(max_iter), disable=disable_progress)
    for _ in pbar:
        # Update X
        for k in range(len(dim)):
            X[k] = mat2ten(
                svt(ten2mat(M - T[k] / rho, k), alpha[k] / rho), dim, k
            )
            
        # Update M
        M[pos_missing] = torch.mean(X + T / rho, dim=0)[pos_missing]
        
        # Update T
        T = T + rho * (X - M.unsqueeze(0).expand_as(X))
        
        tensor_hat = torch.einsum('k, kmnt -> mnt', alpha, X)
        
        # Compute the error
        tol = (torch.linalg.norm(tensor_hat - last_tensor) / \
            torch.linalg.norm(last_tensor)).item()
        last_tensor = tensor_hat.clone()

        if evaluate and exists(eval_mask):
            rmse = calc_rmse(tensor_hat, dense_tensor, eval_mask).item()
            pbar.set_postfix({
                "RMSE": rmse,
                "tol": tol
            })
        else:
            pbar.set_postfix({"tol": tol})
        
        if tol < epsilon:
            break

    if evaluate and exists(eval_mask):
        print(f"Imputation MAE:  {calc_mae(tensor_hat, dense_tensor, eval_mask).item():.6f}")
        print(f"Imputation RMSE: {calc_rmse(tensor_hat, dense_tensor, eval_mask).item():.6f}")
        print(f"Imputation MRE: {calc_mre(tensor_hat, dense_tensor, eval_mask).item():.6f}")
        print(f"Imputation MAPE: {calc_mape(tensor_hat, dense_tensor, eval_mask).item():.6f}")
    
    if exact_output:
        pos_known = torch.where(train_mask == 1)
        tensor_hat[pos_known] = dense_tensor[pos_known]
    
    return tensor_hat