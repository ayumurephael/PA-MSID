"""Prior-Anchored & DOF-Bounded MSID."""
from .config import ModelConfig

__all__ = ["ModelConfig", "PAMSID", "structural_counts"]


def __getattr__(name):
    if name in ("PAMSID", "structural_counts"):
        from . import model
        return getattr(model, name)
    raise AttributeError(name)
