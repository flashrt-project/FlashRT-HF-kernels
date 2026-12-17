"""FlashRT native VLA pipeline provider for SM120."""
import importlib.util
import sys
import threading

from . import _ops
from ._ops import ops

__all__ = ["install", "quantize_fp8"]
_lock = threading.RLock()
_names = ("flash_rt_kernels", "flash_rt_fa2")
_installed = None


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


def install():
    """Register the complete pair before capture, once per process."""
    import torch
    import flash_rt

    global _installed
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("The VLA pipeline requires SM120")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Install the pipeline before graph capture")
    with _lock:
        if _installed is not None:
            for n, m in zip(_names, _installed):
                if sys.modules.get("flash_rt." + n) is not m or vars(flash_rt).get(n) is not m:
                    raise ImportError("FlashRT module was replaced after installation")
            return
        for n in _names:
            if n in vars(flash_rt) or importlib.util.find_spec("flash_rt." + n) is not None:
                raise ImportError("Refusing to mix local FlashRT binaries with a Hub pair")
        extension, = [v for v in vars(_ops).values() if
                      isinstance(v, type(sys)) and "_native_pair" in vars(v)]
        pair = extension._native_pair()
        _classes(pair[0])
        for n, m in zip(_names, pair, strict=True):
            if m.__name__ != "flash_rt." + n:
                raise ImportError("Unexpected pipeline module")
            m.__file__ = extension.__file__
            m.__spec__ = importlib.util.spec_from_loader(m.__name__, loader=None, origin=m.__file__)
        for n, m in zip(_names, pair):
            sys.modules[m.__name__] = m
            setattr(flash_rt, n, m)
        _installed = pair
