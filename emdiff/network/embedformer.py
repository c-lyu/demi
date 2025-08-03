"""
1. 取消node embedding，仅使用adaptive embedding代替
2. 使用adaptive graph代替spatial attention
3. 将exog添加到x中
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat, rearrange

from emdiff.utils.common import default
from emdiff.network._base import BaseNetwork
from emdiff.network._registry import register_network
from emdiff.network._layers import TimestepEmbedder, get_activation


class MultiheadAttention(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        qdim=None,
        kdim=None,
        vdim=None,
        add_bias_kv=False,
        dropout=0.0,
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.qdim = default(qdim, embed_dim)
        self.kdim = default(kdim, embed_dim)
        self.vdim = default(vdim, embed_dim)
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.add_bias_kv = add_bias_kv
        self.dropout = dropout
        
        self.q_proj = nn.Linear(self.qdim, embed_dim, bias=add_bias_kv)
        self.k_proj = nn.Linear(self.kdim, embed_dim, bias=add_bias_kv)
        self.v_proj = nn.Linear(self.vdim, embed_dim, bias=add_bias_kv)
        
        self.out_proj = nn.Linear(embed_dim, embed_dim)
    
    def reset_parameters(self):
        nn.init.kaiming_normal_(self.q_proj.weight)
        nn.init.kaiming_normal_(self.k_proj.weight)
        nn.init.kaiming_normal_(self.v_proj.weight)
        nn.init.kaiming_normal_(self.out_proj.weight)
        if self.add_bias_kv:
            nn.init.zeros_(self.q_proj.bias)
            nn.init.zeros_(self.k_proj.bias)
            nn.init.zeros_(self.v_proj.bias)
        nn.init.zeros_(self.out_proj.bias)
    
    def forward(
        self,
        q, k, v,
        attn_mask=None,
        is_causal=False,
        return_attn_weights=False
    ):
        # q: (batch, ..., seq_len, embed_dim)
        # k: (batch, ..., seq_len, kdim)
        # v: (batch, ..., seq_len, vdim)
        # attn_mask: (batch, ..., seq_len, seq_len)
        
        device = q.device
        q_len = q.size(-2)
        k_len = k.size(-2)
        
        query = self.q_proj(q)
        key = self.k_proj(k)
        value = self.v_proj(v)
        
        query = rearrange(query, "b ... s (h d) -> b ... h s d", h=self.num_heads)
        key = rearrange(key, "b ... s (h d) -> b ... h s d", h=self.num_heads)
        value = rearrange(value, "b ... s (h d) -> b ... h s d", h=self.num_heads)
        
        if return_attn_weights:
            attn_weights = torch.einsum("b ... h i d, b ... h j d -> b ... h i j", query, key) * self.scale
            
            attn_bias = torch.zeros(q_len, k_len, dtype=query.dtype, device=device)
            if is_causal:
                assert attn_mask is None
                causal_mask = torch.ones(q_len, k_len, dtype=torch.bool, device=device).tril()
                attn_bias.masked_fill_(causal_mask.logical_not(), float("-inf"))
                attn_bias.to(query.dtype)

            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
                else:
                    attn_bias += attn_mask
            
            attn_weights += attn_bias
            attn_weights = attn_weights.softmax(dim=-1)
            attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)
            
            out = torch.einsum("... i j, ... j d -> ... i d", attn_weights, value)
            out = rearrange(out, "... h s d -> ... s (h d)")
            
            out = self.out_proj(out)
            return out, attn_weights
        else:
            dropout_p = self.dropout if self.training else 0.0
            out = F.scaled_dot_product_attention(
                query=query,
                key=key,
                value=value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal
            )
            out = rearrange(out, "... h s d -> ... s (h d)")
            out = self.out_proj(out)
            return out


class FinalLayer(nn.Module):
    def __init__(
        self,
        x_emb_size,
        output_size,
        ffn_size=None,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(x_emb_size)
        self.ffn = FeedForward(x_emb_size, ffn_size)
        self.norm2 = nn.LayerNorm(x_emb_size)
        self.fc_out = nn.Linear(x_emb_size, output_size)

    def reset_parameters(self):
        self.norm1.reset_parameters()
        self.norm2.reset_parameters()
        self.ffn.reset_parameters()
        nn.init.kaiming_normal_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)
    
    def forward(self, x):
        """
        x: (batch, window, n_nodes, x_emb_size)
        """
        # Feed-forward network with normalization and residual connection
        x_res = x
        x = self.norm1(x)
        x = self.ffn(x)
        x = x + x_res

        # Final normalization
        x = self.norm2(x)

        # Output projection
        x = self.fc_out(x)  # (batch, window, n_nodes, output_size)
        return x


class TemporalLayer(nn.Module):
    def __init__(
        self,
        x_emb_size,
        c_emb_size,
        ffn_size=None,
        num_heads=4,
        attn_bias=False,
        dropout=0.0
    ):
        super().__init__()
        self.self_attn = MultiheadAttention(
            embed_dim=x_emb_size,
            num_heads=num_heads,
            add_bias_kv=attn_bias,
            dropout=dropout
        )
        self.cross_attn = MultiheadAttention(
            embed_dim=x_emb_size,
            num_heads=num_heads,
            kdim=c_emb_size,
            vdim=c_emb_size,
            add_bias_kv=attn_bias,
            dropout=dropout
        )
        self.norm1 = nn.LayerNorm(x_emb_size)
        self.norm2 = nn.LayerNorm(x_emb_size)
        self.norm3 = nn.LayerNorm(x_emb_size)
        
        self.ffn = FeedForward(x_emb_size, ffn_size)
    
    def reset_parameters(self):
        self.self_attn.reset_parameters()
        self.cross_attn.reset_parameters()
        self.norm1.reset_parameters()
        self.norm2.reset_parameters()
        self.norm3.reset_parameters()
        self.ffn.reset_parameters()
    
    def forward(self, x, c):
        """
        x: (batch, window, n_nodes, x_emb_size)
        c: (batch, window, c_emb_size)
        """
        batch_size, window_size, n_nodes, x_emb_size = x.size()
        
        # Reshape x and c to match the dimensions
        x = rearrange(x, "b w n e -> b n w e")
        c = repeat(c, "b w e -> b n w e", n=n_nodes)
        
        # Self-attention with normalization and residual connection
        x_res = x
        x = self.norm1(x)
        x = self.self_attn(x, x, x)
        x = x + x_res
        
        # Cross-attention with normalization and residual connection
        x_res = x
        x = self.norm2(x)
        x = self.cross_attn(x, c, c)
        x = x + x_res
        
        # Feed-forward network with normalization and residual connection
        x_res = x
        x = self.norm3(x)
        x = self.ffn(x)
        x = x + x_res
        
        # Restore original dimensions
        x = rearrange(x, "b n w e -> b w n e")
        return x


class SpatialLayer(nn.Module):
    def __init__(
        self,
        x_emb_size,
        c_emb_size,
        ffn_size=None,
        num_heads=4,
        attn_bias=False,
        adaptive_emb_size=64,
        dropout=0.0
    ):
        super().__init__()
        self.emb_attn = MultiheadAttention(
            embed_dim=x_emb_size,
            num_heads=num_heads,
            qdim=adaptive_emb_size,
            kdim=adaptive_emb_size,
            add_bias_kv=attn_bias,
            dropout=dropout
        )
        self.cross_attn = MultiheadAttention(
            embed_dim=x_emb_size,
            num_heads=num_heads,
            kdim=c_emb_size,
            vdim=c_emb_size,
            add_bias_kv=attn_bias,
            dropout=dropout
        )
        self.norm1 = nn.LayerNorm(x_emb_size)
        self.norm2 = nn.LayerNorm(x_emb_size)
        self.norm3 = nn.LayerNorm(x_emb_size)
        
        self.ffn = FeedForward(x_emb_size, ffn_size)
    
    def reset_parameters(self):
        self.emb_attn.reset_parameters()
        self.cross_attn.reset_parameters()
        self.norm1.reset_parameters()
        self.norm2.reset_parameters()
        self.norm3.reset_parameters()
        self.ffn.reset_parameters()
    
    def forward(self, x, c, node_emb):
        """
        x: (batch, window, n_nodes, x_emb_size)
        c: (batch, window, c_emb_size)
        node_emb: (batch, window, n_nodes, x_emb_size)
        """
        batch_size, window_size, n_nodes, x_emb_size = x.size()
        
        # Reshape x and c to match the dimensions
        c = repeat(c, "b w e -> b w n e", n=n_nodes)
        
        # Self-attention with normalization and residual connection
        x_res = x
        x = self.norm1(x)
        x = self.emb_attn(node_emb, node_emb, x)
        x = x + x_res
        
        # Cross-attention with normalization and residual connection
        x_res = x
        x = self.norm2(x)
        x = self.cross_attn(x, c, c)
        x = x + x_res
        
        # Feed-forward network with normalization and residual connection
        x_res = x
        x = self.norm3(x)
        x = self.ffn(x)
        x = x + x_res
        
        return x


class FeedForward(nn.Module):
    def __init__(
        self,
        embed_dim,
        ffn_dim=None,
        activation="silu"
    ):
        super().__init__()
        if ffn_dim is None:
            ffn_dim = embed_dim * 4
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        
        self.activate = get_activation(activation)
        
    def reset_parameters(self):
        nn.init.kaiming_normal_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_normal_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
    
    def forward(self, x):
        return self.fc2(self.activate(self.fc1(x)))


@register_network("embedformer")
class EmbedFormer(BaseNetwork):
    def __init__(
        self,
        in_size: int,
        n_nodes: int,
        window: int,
        exog_size: int = 0,
        learned_var: bool = False,
        input_emb_size: int = 32,
        timestep_emb_size: int = 64,
        exog_emb_size: int = 64,
        adaptive_emb_size: int = 64,
        n_layers: int = 2,
        n_temporal_heads: int = 4,
        temporal_attn_bias: bool = False,
        temporal_ffn_size: int = 128,
        n_spatial_heads: int = 4,
        spatial_attn_bias: bool = False,
        spatial_ffn_size: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__(
            in_size=in_size,
            n_nodes=n_nodes,
            window=window,
            exog_size=exog_size,
            learned_var=learned_var,
        )
        
        # Embedding sizes
        self.input_emb_size = input_emb_size
        self.timestep_emb_size = timestep_emb_size
        self.exog_emb_size = exog_emb_size
        self.adaptive_emb_size = adaptive_emb_size
        
        self.c_emb_size = timestep_emb_size
        self.x_emb_size = input_emb_size + adaptive_emb_size + exog_emb_size
        
        # Input projection
        self.input_proj = nn.Linear(in_size, input_emb_size)
        self.timestep_emb = TimestepEmbedder(timestep_emb_size, input_emb_size)
        self.exog_proj = nn.Linear(exog_size, exog_emb_size)
        
        # Adaptive embedding
        self.adaptive_emb = nn.Parameter(torch.empty(window, n_nodes, self.adaptive_emb_size))
        
        # Spatio-Temporal Blocks
        self.temporal_layers = nn.ModuleList([
            TemporalLayer(
                x_emb_size=self.x_emb_size,
                c_emb_size=self.c_emb_size,
                ffn_size=temporal_ffn_size,
                num_heads=n_temporal_heads,
                attn_bias=temporal_attn_bias,
                dropout=dropout
            )
            for _ in range(n_layers)
        ])
        self.spatial_layers = nn.ModuleList([
            SpatialLayer(
                x_emb_size=self.x_emb_size,
                c_emb_size=self.c_emb_size,
                ffn_size=spatial_ffn_size,
                num_heads=n_spatial_heads,
                attn_bias=spatial_attn_bias,
                adaptive_emb_size=adaptive_emb_size,
                dropout=dropout
            )
            for _ in range(n_layers)
        ])
        
        # Final layer
        self.final_layer = FinalLayer(self.x_emb_size, in_size)
        
        self.reset_parameters()
        
    def reset_parameters(self):
        self.input_proj.reset_parameters()
        self.timestep_emb.reset_parameters()
        self.exog_proj.reset_parameters()
        
        nn.init.kaiming_uniform_(self.adaptive_emb)
        
        for t_layer, s_layer in zip(self.temporal_layers, self.spatial_layers):
            t_layer.reset_parameters()
            s_layer.reset_parameters()
        
        self.final_layer.reset_parameters()
        
    def forward(self, x, timesteps, u, *args, **kwargs):
        """
        x: traffic data (batch window n_nodes in_size)
        timesteps: diffusion time steps (batch)
        u: datetime information (batch window exog_size)
        """
        
        batch_size = x.size(0)
        
        # == Conditioning ==
        # == - diffusion time steps ==
        timesteps = repeat(self.timestep_emb(timesteps), "b e -> b w e", w=self.window)
        c = timesteps
        # timesteps: (batch window timestep_emb_size)
        
        # == Input Embedding ==
        # == - input projection ==
        # == - adaptive embedding ==
        # == - datetime embedding ==
        x = self.input_proj(x)
        # x: (batch window n_nodes input_emb_size)
        
        features = [x]
        b_adaptive_emb = repeat(self.adaptive_emb, "w n e -> b w n e", b=batch_size)
        features.append(b_adaptive_emb)
        # adaptive_emb: (batch window n_nodes adaptive_emb_size)
        if self.exog_emb_size > 0:
            u = self.exog_proj(u)
            u = repeat(u, "b w e -> b w n e", n=self.n_nodes)
            features.append(u)
            # datetime_emb: (batch window n_nodes exog_emb_size)
        x = torch.cat(features, dim=-1)
        assert x.size(-1) == self.x_emb_size
        # x: (batch window n_nodes x_emb_size)
        del features

        # == Spatio-Temporal Blocks ==
        for t_layer, s_layer in zip(self.temporal_layers, self.spatial_layers):
            x = t_layer(x, c)
            x = s_layer(x, c, b_adaptive_emb)
        
        # == Output Layer ==
        x = self.final_layer(x)

        return x
