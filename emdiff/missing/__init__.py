import emdiff.missing.random
import emdiff.missing.block
import emdiff.missing.blackout
from emdiff.missing._registry import get_missing_pattern


def create_missing_pattern(name: str):
    missing_cls = get_missing_pattern(name)
    return missing_cls()
