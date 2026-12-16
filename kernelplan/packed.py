"""Specialize each scalar graph for a single varying input on an exact rational axis."""

from array import array
import ctypes as c
from functools import lru_cache


def _specialize(kernel, axis):
    """Emit the fixed subgraph once and only its varying dependents inside the loop."""
    varying = {axis}
    fixed = [f"let r{i} = x{i};" for i in range(kernel.arity) if i != axis]
    hot = []
    for i, _, args, statement in kernel.instructions():
        if varying.isdisjoint(args):
            fixed.append(statement)
        else:
            varying.add(i)
            hot.append(statement)
    if kernel.output not in varying:
        return f"{axis} => {{ {' '.join(fixed)} out.fill(r{kernel.output}); }}"
    return f"""
        {axis} => {{
            {' '.join(fixed)}
            let mut numerator = start;
            for dst in out {{
                let r{axis} = numerator / den;
                {' '.join(hot)}
                *dst = r{kernel.output};
                numerator += step;
            }}
        }}"""


def source(kernels):
    # Only the number of levels is needed across the full column. The caller
    # can locate the retained witnesses by binary search on the values.
    exports = ["""
    #[no_mangle]
    pub unsafe extern "C" fn ordered_levels(src: *const f64, len: usize) -> usize {
        let values = std::slice::from_raw_parts(src, len);
        let mut previous = values[0];
        let ascending = previous <= values[len - 1];
        let mut levels = 1;
        for &v in values {
            if !v.is_finite() || (if ascending { v < previous } else { v > previous }) {
                return 0;
            }
            levels += (v != previous) as usize;
            previous = v;
        }
        levels
    }
    """]
    for k in kernels:
        params = ", ".join(f"x{i}: f64" for i in range(k.arity))
        args = ", ".join(f"x{i}" for i in range(k.arity))
        arms = [_specialize(k, i) for i in range(k.arity)]
        exports.append(f"""
        #[no_mangle]
        pub unsafe extern "C" fn {k.symbol}_series(dst: *mut f64, n: usize,
                start: f64, step: f64, den: f64, axis: usize, {params}) {{
            let out = std::slice::from_raw_parts_mut(dst, n);
            match axis {{
                {' '.join(arms)}
                _ => out.fill({k.symbol}({args})),
            }}
        }}""")
    return "\n".join(exports)


class Series:
    """Reuse the library's batched entry points. All pointers refer to owned Python buffers."""

    def __init__(self, library):
        self.library = library
        self._levels = library.ordered_levels
        self._levels.argtypes = [c.POINTER(c.c_double), c.c_size_t]
        self._levels.restype = c.c_size_t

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

    def ordered_levels(self, values):
        """Count distinct values in order. Return zero on reversal or nonfinite input."""
        if not isinstance(values, array) or values.typecode != "d" or not values:
            raise ValueError("Expected a nonempty binary64 array")
        n = len(values)
        return self._levels((c.c_double * n).from_buffer(values), n)
