import torch.optim as optim


__OPTIMIZER__ = {
    "adam": optim.Adam,
    "adamw": optim.AdamW,
    "sgd": optim.SGD,
}

def get_optimizer(name: str):
    if __OPTIMIZER__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined!")
    return __OPTIMIZER__[name]


def create_optimizer(name, params, **kwargs):
    return get_optimizer(name)(params, **kwargs)
