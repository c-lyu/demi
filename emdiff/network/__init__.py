# EmbedFormer models
import emdiff.network.embedformer

from emdiff.network._registry import get_network


def create_network(
    name: str,
    in_size: int,
    n_nodes: int,
    window: int,
    exog_size: int = 0,
    learned_var: bool = False,
    *args,
    **kwargs
):
    network_cls = get_network(name)
    return network_cls(
        in_size=in_size,
        n_nodes=n_nodes,
        window=window,
        exog_size=exog_size,
        learned_var=learned_var,
        *args,
        **kwargs
    )
