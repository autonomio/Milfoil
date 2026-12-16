"""Generate one pass per graph over an exact rational axis with broadcast parameters."""

from array import array
import ctypes as c
from functools import lru_cache
from pathlib import Path


def _specialize(kernel, axis):
    """Propagate variation through the DAG. Broadcast only at the fixed/varying boundary."""
    varying = {axis}
    broadcast = set()
    fixed = [f"let r{i} = x{i};" for i in range(kernel.arity) if i != axis]
    hot = []
    for i, name, args, statement in kernel.instructions():
        if varying.isdisjoint(args):
            fixed.append(statement)
        else:
            varying.add(i)
            broadcast.update(set(args) - varying)
            op = "$" + name if name in {"add", "sub", "mul", "div", "neg"} else name
            operands = ", ".join(f"r{j}" for j in args)
            hot.append(f"let r{i} = {op}({operands});")
    if kernel.output not in varying:
        return f"{axis} => {{ {' '.join(fixed)} out.fill(r{kernel.output}); return out.len(); }}"
    fixed.extend(f"let r{i} = $splat(r{i});" for i in sorted(broadcast))
    return f"""
        {axis} => {{
            {' '.join(fixed)}
            let offsets: $raw = transmute(std::array::from_fn::<f64, WIDTH, _>(|j| j as f64 * step));
            let denominator = $splat(den);
            for dst in out.chunks_exact_mut(WIDTH) {{
                let base = $splat(start + (i as f64) * step);
                let r{axis} = $div($add(base, offsets), denominator);
                {' '.join(hot)}
                dst.copy_from_slice(&transmute::<$raw, [f64; WIDTH]>(r{kernel.output}));
                i += WIDTH;
            }}
        }}"""


def source(kernels):
    loops, exports = [], []
    for k in kernels:
        ident = k.symbol
        params = ", ".join(f"x{i}: f64" for i in range(k.arity))
        args = ", ".join(f"x{i}" for i in range(k.arity))
        formals = f"start: f64, step: f64, den: f64, axis: usize, {params}"
        actuals = f"out, start, step, den, axis, {args}"
        scalar = ", ".join(f"if axis == {i} {{ tick }} else {{ x{i} }}" for i in range(k.arity))
        arms = [_specialize(k, i) for i in range(k.arity)]
        loops.append(f"""
        #[target_feature(enable = $feature)]
        pub unsafe fn {ident}(out: &mut [f64], {formals}) -> usize {{
            let mut i = 0;
            match axis {{
                {' '.join(arms)}
                _ => {{ out.fill(super::{ident}({args})); return out.len(); }}
            }}
            i
        }}""")
        exports.append(f"""
        #[no_mangle]
        pub unsafe extern "C" fn {ident}_series(dst: *mut f64, n: usize, {formals}) {{
            let out = std::slice::from_raw_parts_mut(dst, n);
            let first = match kernel_width() {{
                #[cfg(target_arch = "x86_64")]
                4 => avx::{ident}({actuals}),
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                2 => base::{ident}({actuals}),
                _ => 0,
            }};
            for i in first..n {{
                let tick = (start + (i as f64) * step) / den;
                out[i] = {ident}({scalar});
            }}
        }}""")
    template = Path(__file__).with_name("vector.rs").read_text()
    return template.replace("// GENERATED LOOPS", "\n".join(loops)) + "\n".join(exports)


class Series:
    """Reuse the library's packed entry points. All pointers refer to owned Python buffers."""

    def __init__(self, library):
        self.library = library
        library.kernel_width.restype = c.c_size_t
        self.width = library.kernel_width()
        self._runs = library.ordered_runs
        self._runs.argtypes = [c.POINTER(c.c_double), c.c_size_t, c.POINTER(c.c_uint32)]
        self._runs.restype = c.c_size_t

    @lru_cache(maxsize=64)
    def _bind(self, kernel):
        fn = getattr(self.library, kernel.symbol + "_series")
        fn.argtypes = [c.POINTER(c.c_double), c.c_size_t, c.c_double, c.c_double, c.c_double,
                       c.c_size_t, *([c.c_double] * kernel.arity)]
        fn.restype = None
        return fn

    def fill(self, output, offset, count, kernel, axis, args, start, step, denominator):
        """Replace one argument with (start + i * step) / denominator for each output."""
        if (not isinstance(output, array) or output.typecode != "d"
                or any(type(x) is not int for x in (offset, count, axis, start, step, denominator))
                or offset < 0 or count < 1 or offset + count > len(output)
                or len(args) != kernel.arity or not 0 <= axis <= kernel.arity or denominator <= 0):
            raise ValueError("Invalid kernel span or operands")
        # axis == arity broadcasts every argument (an invariant result).
        delta = (count - 1) * step
        if max(map(abs, (start, delta, start + delta, denominator, step))) > 2**53:
            raise ValueError("Lattice exceeds exact binary64 integer range")
        dst = (c.c_double * count).from_buffer(output, offset * output.itemsize)
        self._bind(kernel)(dst, count, start, step, denominator, axis, *args)

    def runs(self, values):
        if not isinstance(values, array) or values.typecode != "d" or not 0 < len(values) < 2**32:
            raise ValueError("Expected a nonempty binary64 array")
        n = len(values)
        indices = (c.c_uint32 * n)()
        count = self._runs((c.c_double * n).from_buffer(values), n, indices)
        return memoryview(indices).cast("B").cast("I")[:count]
