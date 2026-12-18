"""SM120 FlashRT compatibility component."""
from types import ModuleType

from . import _ops
from ._ops import ops

_COMPONENT = ("be016d480e25bf228d43f50a2729ecabf28c055f", 1, "core")
__all__ = ["quantize_fp8"]


def quantize_fp8(input, scale):
    """Quantize contiguous BF16 blocks using a single FP32 device scale."""
    return ops.quantize_fp8(input, scale)


def _classes(core):
    def method(name, fn):
        def call(self, *args, **kwargs):
            return fn(self, *args, **kwargs)
        call.__name__ = name
        call.__doc__ = name + "(" + fn.__doc__.split("(", 1)[1]
        return call

    def constructor(create):
        def init(self):
            self._native_handle = create()
        init.__doc__ = "__init__(self)"
        return init

    for name in ("FvkContext", "GemmRunner"):
        prefix = f"_{name}_"
        attrs = {"__module__": core.__name__, "__slots__": ("_native_handle",)}
        for key in tuple(vars(core)):
            if not key.startswith(prefix):
                continue
            fn = vars(core).pop(key)
            member = key[len(prefix):]
            if member == "new":
                attrs["__init__"] = constructor(fn)
            else:
                bound = method(member, fn)
                attrs[member] = property(bound) if member == "handle_ptr" else bound
        setattr(core, name, type(name, (), attrs))


def _load_component():
    extension, = [v for v in vars(_ops).values()
                  if isinstance(v, ModuleType) and "_native_component" in vars(v)]
    part = extension._native_component()
    part.__file__ = extension.__file__
    _classes(part)
    return part
