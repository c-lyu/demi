import math
import torch
import torch.nn as nn


def get_activation(activation, **kwargs):
    match activation:
        case 'relu':
            return nn.ReLU(**kwargs)
        case 'leaky_relu':
            return nn.LeakyReLU(**kwargs)
        case 'gelu':
            return nn.GELU(**kwargs)
        case 'silu':
            return nn.SiLU(**kwargs)
        case 'tanh':
            return nn.Tanh(**kwargs)
        case 'sigmoid':
            return nn.Sigmoid(**kwargs)
        case 'none':
            return nn.Identity()
        case _:
            raise NotImplementedError(f"Activation '{activation}' not implemented.")


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        
    def reset_parameters(self):
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class RevIN(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=True):
        """
        :param num_features: the number of features or channels
        :param eps: a value added for numerical stability
        :param affine: if True, RevIN has learnable affine parameters
        """
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.reset_parameters()
    
    @property
    def __is_fitted(self):
        return hasattr(self, 'mean') and hasattr(self, 'stdev')
    
    def fit(self, x):
        """
        Fit the RevIN layer to the input tensor x.
        :param x: a tensor of shape (N, C, H, W) or (N, C, L)
        """
        self._get_statistics(x)

    def forward(self, x, mode:str):
        # x: 
        if mode == 'norm':
            x = self._normalize(x)
        elif mode == 'denorm':
            assert self.__is_fitted, "RevIN layer must be fitted before denormalizing."
            x = self._denormalize(x)
        else: raise NotImplementedError
        return x

    def reset_parameters(self):
        # initialize RevIN params: (C,)
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))
    
    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        var = torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False).detach()
        stdev = torch.sqrt(var).detach()
        is_constant = var < self.eps
        self.mean = torch.where(is_constant, torch.zeros_like(mean), mean)
        self.stdev = torch.where(is_constant, torch.ones_like(stdev), stdev)

    def _normalize(self, x):
        x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps**2)
        x = x * self.stdev
        x = x + self.mean
        return x
