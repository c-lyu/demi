__NETWORK__ = {}

def register_network(name: str):
    def wrapper(cls):
        if __NETWORK__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __NETWORK__[name] = cls
        return cls
    return wrapper

def get_network(name: str):
    if __NETWORK__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined!")
    return __NETWORK__[name]
