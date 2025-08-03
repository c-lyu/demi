__DATASET__ = {}

def register_dataset(name: str):
    def wrapper(cls):
        if __DATASET__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __DATASET__[name] = cls
        return cls
    return wrapper

def get_dataset(name: str):
    if __DATASET__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined!")
    return __DATASET__[name]
