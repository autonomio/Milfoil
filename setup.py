"""Build the optional platform library when the Rust compiler is available."""

from pathlib import Path
import shutil
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class Kernels(build_ext):
    def build_extension(self, ext):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            from formalgen.kernels import KERNELS
            from kernelplan import build
            output = Path(self.get_ext_fullpath(ext.name))
            output.parent.mkdir(parents=True, exist_ok=True)
            build(KERNELS, self.build_temp, output)
        finally:
            sys.path.pop(0)


setup(ext_modules=[Extension("formalgen._kernels", sources=[])] if shutil.which("rustc") else [],
      cmdclass={"build_ext": Kernels})
