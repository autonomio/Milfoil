"""Bind only the kernels shipped with this installation."""

import ctypes
from hashlib import sha256
from pathlib import Path
from sysconfig import get_config_var

from .kernels import KERNELS


_path = Path(__file__).with_name("_kernels" + get_config_var("EXT_SUFFIX"))
_library = ctypes.CDLL(str(_path)) if _path.is_file() else None
BACKEND = dict(backend="rust", binary=sha256(_path.read_bytes()).hexdigest()) if _library else dict(backend="python")
memoryless, wide_window, short_window, any_success = (
    k.bind(_library) if _library else k for k in KERNELS
)
