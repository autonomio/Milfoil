// Each generated graph is inlined into the loop for the selected hardware.
// No fast-math reassociation or approximate transcendental operations.
macro_rules! vectors {
    ($raw:ty, $width:literal, $splat:ident, $add:ident, $sub:ident, $mul:ident, $div:ident, $neg:expr) => {
        use std::mem::transmute;
        pub const WIDTH: usize = $width;

        #[derive(Clone, Copy)]
        pub struct V($raw);

        impl V {
            #[inline(always)]
            pub unsafe fn splat(x: f64) -> Self {
                Self($splat(x))
            }

            #[inline(always)]
            pub unsafe fn ticks(first: f64, step: f64) -> Self {
                let lanes: [f64; WIDTH] = std::array::from_fn(|i| first + i as f64 * step);
                Self(transmute(lanes))
            }

            #[inline(always)]
            pub unsafe fn store(self, dst: &mut [f64]) {
                let lanes: [f64; WIDTH] = transmute(self.0);
                dst.copy_from_slice(&lanes);
            }

            #[inline(always)]
            fn lanes(self) -> [f64; WIDTH] {
                unsafe { transmute(self.0) }
            }

            #[inline(always)]
            pub fn powf(self, other: Self) -> Self {
                let (x, y) = (self.lanes(), other.lanes());
                let r: [f64; WIDTH] = std::array::from_fn(|i| x[i].powf(y[i]));
                unsafe { Self(transmute(r)) }
            }

            #[inline(always)]
            pub fn exp_m1(self) -> Self {
                unsafe { Self(transmute(self.lanes().map(f64::exp_m1))) }
            }

            #[inline(always)]
            pub fn ln_1p(self) -> Self {
                unsafe { Self(transmute(self.lanes().map(f64::ln_1p))) }
            }
        }

        impl std::ops::Neg for V {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                unsafe { Self(($neg)(self.0)) }
            }
        }
        arithmetic!(Add, add, $add);
        arithmetic!(Sub, sub, $sub);
        arithmetic!(Mul, mul, $mul);
        arithmetic!(Div, div, $div);
        // GENERATED LOOPS
    };
}

macro_rules! arithmetic {
    ($trait:ident, $method:ident, $op:ident) => {
        impl std::ops::$trait for V {
            type Output = Self;
            #[inline(always)]
            fn $method(self, rhs: Self) -> Self {
                unsafe { Self($op(self.0, rhs.0)) }
            }
        }
    };
}

#[cfg(target_arch = "aarch64")]
mod base {
    use std::arch::aarch64::*;
    vectors!(float64x2_t, 2, vdupq_n_f64, vaddq_f64, vsubq_f64, vmulq_f64, vdivq_f64, vnegq_f64);
}

#[cfg(target_arch = "x86_64")]
mod base {
    use std::arch::x86_64::*;
    vectors!(__m128d, 2, _mm_set1_pd, _mm_add_pd, _mm_sub_pd, _mm_mul_pd, _mm_div_pd,
             |x| _mm_xor_pd(x, _mm_set1_pd(-0.0)));
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use std::arch::x86_64::*;
    vectors!(__m256d, 4, _mm256_set1_pd, _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd,
             _mm256_div_pd, |x| _mm256_xor_pd(x, _mm256_set1_pd(-0.0)));
}

#[no_mangle]
pub extern "C" fn kernel_width() -> usize {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx") {
        return avx::WIDTH;
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    return base::WIDTH;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    return 1;
}

// Mark every distinct level in a monotone stream. A reversal returns zero so
// the caller can use the general summarizer without reevaluating any point.
#[no_mangle]
pub unsafe extern "C" fn ordered_runs(src: *const f64, len: usize, dst: *mut u32) -> usize {
    // The binding owns two disjoint buffers of len elements throughout this call.
    let values = std::slice::from_raw_parts(src, len);
    let indices = std::slice::from_raw_parts_mut(dst, len);
    let mut count = 1;
    indices[0] = 0;
    let ascending = values[0] <= values[len - 1];
    let mut previous = values[0];
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return 0;
        }
        if v != previous {
            if (v > previous) != ascending {
                return 0;
            }
            indices[count] = i as u32;
            count += 1;
            previous = v;
        }
    }
    count
}
