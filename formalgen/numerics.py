"""Bind only the kernels shipped with this installation."""

import ctypes
from hashlib import sha256
from pathlib import Path
from sysconfig import get_config_var

from kernelplan.packed import Series

from .kernels import KERNELS


_path = Path(__file__).with_name("_kernels" + get_config_var("EXT_SUFFIX"))
_library = ctypes.CDLL(str(_path)) if _path.is_file() else None
BACKEND = dict(backend="rust", binary=sha256(_path.read_bytes()).hexdigest()) if _library else dict(backend="python")
series = Series(_library) if _library else None
memoryless, wide_window, short_window, any_success, connected = (
    k.bind(_library) if _library else k for k in KERNELS
)
