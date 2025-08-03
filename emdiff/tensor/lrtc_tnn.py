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


def svt_tnn(mat, alpha, rho, theta):
    tau = alpha / rho
    m, n = mat.shape
    if 2 * m < n:
        u, s, vh = torch.linalg.svd(mat @ mat.T, full_matrices=False)
        s = torch.sqrt(s)
        idx = torch.sum(s > tau)
        mid = torch.zeros(idx, device=mat.device)
        mid[:theta] = 1
        mid[theta:idx] = (s[theta:idx] - tau) / s[theta:idx]
        return (u[:, :idx] @ torch.diag(mid)) @ (u[:, :idx].T @ mat)
    elif m > 2 * n:
        return svt_tnn(mat.T, alpha, rho, theta).T
    u, s, vh = torch.linalg.svd(mat, full_matrices=False)
    idx = torch.sum(s > tau)
    vec = s[:idx].clone()
    vec[theta:idx] = s[theta:idx] - tau
    return u[:, :idx] @ torch.diag(vec) @ vh[:idx, :]


@torch.no_grad()
def lrtc_tnn(
    dense_tensor : Tensor,
    sparse_tensor : Tensor,
    alpha : Tensor = torch.full((3,), 1 / 3),
    rho : float = 1e-5,
    theta : float = 0.2,
    epsilon : float = 1e-4,
    max_iter : int = 100,
    init_mean: bool = False,
    train_mask : Tensor = None,
    eval_mask : Tensor = None,
    evaluate : bool = False,
    exact_output: bool = False,
    disable_progress : bool = False,
    device : str | torch.device = "cpu"
):
    """Low-Rank Tensor Completion with Truncated Nuclear Norm, LRTC-TNN."""
    dense_tensor = dense_tensor.to(device)
    sparse_tensor = sparse_tensor.to(device)
    alpha = alpha.to(device)
    pos_missing = torch.where(train_mask == 0)
    
    dim = torch.tensor(sparse_tensor.shape)
    
    X = torch.zeros((len(dim), *dim), device=device)
    T = torch.zeros((len(dim), *dim), device=device)
    M = sparse_tensor.clone()
    last_tensor = sparse_tensor.clone()
    
    if init_mean:
        M[train_mask == 0] = torch.mean(sparse_tensor[torch.where(train_mask == 1)])
    
    pbar = tqdm(range(max_iter), disable=disable_progress)
    for it in pbar:
        rho = min(rho * 1.05, 1e5)
        
        # Update X
        for k in range(len(dim)):
            X[k] = mat2ten(svt_tnn(ten2mat(M - T[k] / rho, k), alpha[k], 
                                   rho, int(torch.ceil(theta * dim[k]))), dim, k)
            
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
            pbar.set_postfix({
                "RMSE": calc_rmse(tensor_hat, dense_tensor, eval_mask).item(),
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