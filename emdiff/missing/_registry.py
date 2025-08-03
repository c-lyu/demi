__MISSING__ = {}

def register_missing(name: str):
    def wrapper(cls):
        if __MISSING__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __MISSING__[name] = cls
        return cls
    return wrapper

def get_missing_pattern(name: str):
    if __MISSING__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined!")
    return __MISSING__[name]
