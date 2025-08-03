from typing import Dict, Any, LiteralString
from addict import Dict as Addict


def exists(x):
    """
    Determine whether the given input exists (is not None).

    Args:
        x: The input to check for existence.

    Returns:
        bool: True if x is not None, False otherwise.
    """
    return x is not None


def default(x, d):
    """
    Returns the input value if it exists (is not None), otherwise returns a default value.

    Args:
        x: Any value to check for existence
        d: Default value or callable to return if x does not exist

    Returns:
        x if x exists, otherwise returns d() if d is callable or d if it's a value

    Examples:
        >>> default(None, 5)
        5
        >>> default("hello", lambda: "world") 
        "hello"
        >>> default(None, lambda: "world")
        "world"
    """
    if exists(x):
        return x
    return d() if callable(d) else d


def valid_update(
    d: Dict | Addict,
    k: str,
    v: Any,
    inplace: bool = True
):
    """
    Updates a nested dictionary with a given key-value pair if the value exists.
    This function allows updating deeply nested dictionaries using dot notation for keys.
    For example, 'a.b.c' will update d['a']['b']['c'].
    
    Args:
        d (Dict | Addict): The input dictionary to update
        k (str): The key in dot notation (e.g. 'a.b.c')
        v (Any): The value to set
        inplace (bool, optional): Whether to modify the original dict or return a new copy. 
            Defaults to True.

    Returns:
        Dict | Addict: The updated dictionary. If inplace=True, returns the modified input dictionary.
            If inplace=False, returns a new dictionary copy.

    Example:
        >>> d = {'a': {'b': 1}}
        >>> valid_update(d, 'a.c', 2)
        {'a': {'b': 1, 'c': 2}}
        >>> valid_update(d, 'x.y', None)  # None value is ignored
        {'a': {'b': 1, 'c': 2}}
    """
    if not exists(v):
        return d
        
    if inplace:
        current = d
        *path, last = k.split('.')  # Split 'a.b.c' into ['a', 'b'] and 'c'
        
        # Navigate to the nested dict
        for key in path:
            if key not in current:
                current[key] = Dict()
            current = current[key]
            
        current[last] = v
        return d
    else:
        new_d = d.copy()
        current = new_d
        *path, last = k.split('.')
        
        for key in path:
            if key not in current:
                current[key] = Dict()
            current = current[key]
            
        current[last] = v
        return new_d
