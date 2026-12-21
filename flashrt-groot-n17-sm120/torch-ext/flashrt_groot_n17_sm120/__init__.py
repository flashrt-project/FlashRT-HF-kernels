"""SM120 FlashRT compatibility component."""
from types import ModuleType

from . import _ops
from ._ops import ops

_COMPONENT = ("c09c7dd5a8a39d22fa7b9fa8626343aa5c5f8a35", 4, "groot_n17")
__all__ = []


def _load_component():
    extension, = [v for v in vars(_ops).values()
                  if isinstance(v, ModuleType) and "_native_component" in vars(v)]
    part = extension._native_component()
    part.__file__ = extension.__file__
    return part
