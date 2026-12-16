// Each generated graph is inlined into the loop for the selected hardware.
// No fast-math reassociation or approximate transcendental operations.
// The macro expands arithmetic directly inside feature-qualified loops.
// Only the dispatcher can reach AVX, after checking support at runtime.
macro_rules! vectors {
    ($feature:literal, $raw:ty, $width:literal, $splat:ident, $add:ident, $sub:ident,
     $mul:ident, $div:ident, $neg:ident) => {
        use std::mem::transmute;
        pub const WIDTH: usize = $width;

        #[inline]
        #[target_feature(enable = $feature)]
        unsafe fn pow(x: $raw, y: $raw) -> $raw {
            let a: [f64; WIDTH] = transmute(x);
            let b: [f64; WIDTH] = transmute(y);
            let result: [f64; WIDTH] = std::array::from_fn(|i| a[i].powf(b[i]));
            transmute(result)
        }

        #[inline]
        #[target_feature(enable = $feature)]
        unsafe fn expm1(x: $raw) -> $raw {
            transmute(transmute::<_, [f64; WIDTH]>(x).map(f64::exp_m1))
        }

        #[inline]
        #[target_feature(enable = $feature)]
        unsafe fn log1p(x: $raw) -> $raw {
            transmute(transmute::<_, [f64; WIDTH]>(x).map(f64::ln_1p))
        }

        // GENERATED LOOPS
    };
}

#[cfg(target_arch = "aarch64")]
mod base {
    use std::arch::aarch64::*;
    vectors!("neon", float64x2_t, 2, vdupq_n_f64, vaddq_f64, vsubq_f64, vmulq_f64, vdivq_f64, vnegq_f64);
}

#[cfg(target_arch = "x86_64")]
mod base {
    use std::arch::x86_64::*;
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn negate(x: __m128d) -> __m128d {
        _mm_xor_pd(x, _mm_set1_pd(-0.0))
    }
    vectors!("sse2", __m128d, 2, _mm_set1_pd, _mm_add_pd, _mm_sub_pd, _mm_mul_pd,
             _mm_div_pd, negate);
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use std::arch::x86_64::*;
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn negate(x: __m256d) -> __m256d {
        _mm256_xor_pd(x, _mm256_set1_pd(-0.0))
    }
    vectors!("avx", __m256d, 4, _mm256_set1_pd, _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd,
             _mm256_div_pd, negate);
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
