"""SM120 FlashRT compatibility component."""
from types import ModuleType

from . import _ops
from ._ops import ops

_COMPONENT = ("be016d480e25bf228d43f50a2729ecabf28c055f", 1, "groot_n17")
__all__ = []


def _load_component():
    extension, = [v for v in vars(_ops).values()
                  if isinstance(v, ModuleType) and "_native_component" in vars(v)]
    part = extension._native_component()
    part.__file__ = extension.__file__
    return part
