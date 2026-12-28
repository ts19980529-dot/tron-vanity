//! Eight 64-bit lanes: a portable version and an AVX-512 version of the same operations.

/// The operations that field arithmetic, Keccak and the address filter need.
///
/// Everything is `#[inline(always)]` so that the AVX-512 code ends up inside one function that
/// enables the instruction set.
pub trait Vector: Copy {
    fn splat(value: u64) -> Self;
    fn load(lanes: &[u64; 8]) -> Self;
    fn store(self) -> [u64; 8];
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn and(self, other: Self) -> Self;
    fn or(self, other: Self) -> Self;
    fn xor(self, other: Self) -> Self;
    /// `self ^ b ^ c`
    fn xor3(self, b: Self, c: Self) -> Self;
    /// `self ^ (!b & c)`
    fn chi(self, b: Self, c: Self) -> Self;
    /// Bits of `a` where `self` is set, bits of `b` elsewhere.
    fn select(self, a: Self, b: Self) -> Self;
    fn shl<const N: u32>(self) -> Self;
    fn shr<const N: u32>(self) -> Self;
    fn rotl<const N: i32>(self) -> Self;
    fn swap_bytes(self) -> Self;
    fn mul_low(self, other: Self) -> Self;
    /// `self + low 52 bits of a * b`; only the low 52 bits of `a` and `b` count.
    fn madd_low(self, a: Self, b: Self) -> Self;
    /// `self + (a * b >> 52)`; only the low 52 bits of `a` and `b` count.
    fn madd_high(self, a: Self, b: Self) -> Self;
    /// One bit per lane where `self <= other`, unsigned.
    fn at_most(self, other: Self) -> u8;
}

#[derive(Clone, Copy)]
pub struct Portable([u64; 8]);

impl Portable {
    #[inline(always)]
    fn zip(self, other: Self, f: impl Fn(u64, u64) -> u64) -> Self {
        Self(std::array::from_fn(|i| f(self.0[i], other.0[i])))
    }

    #[inline(always)]
    fn map(self, f: impl Fn(u64) -> u64) -> Self {
        Self(self.0.map(f))
    }
}

const LOW_52: u64 = (1 << 52) - 1;

fn product_52(a: u64, b: u64) -> u128 {
    u128::from(a & LOW_52) * u128::from(b & LOW_52)
}

impl Vector for Portable {
    #[inline(always)]
    fn splat(value: u64) -> Self {
        Self([value; 8])
    }
    #[inline(always)]
    fn load(lanes: &[u64; 8]) -> Self {
        Self(*lanes)
    }
    #[inline(always)]
    fn store(self) -> [u64; 8] {
        self.0
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.zip(other, u64::wrapping_add)
    }
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.zip(other, u64::wrapping_sub)
    }
    #[inline(always)]
    fn and(self, other: Self) -> Self {
        self.zip(other, |a, b| a & b)
    }
    #[inline(always)]
    fn or(self, other: Self) -> Self {
        self.zip(other, |a, b| a | b)
    }
    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        self.zip(other, |a, b| a ^ b)
    }
    #[inline(always)]
    fn xor3(self, b: Self, c: Self) -> Self {
        self.xor(b).xor(c)
    }
    #[inline(always)]
    fn chi(self, b: Self, c: Self) -> Self {
        self.xor(b.zip(c, |b, c| !b & c))
    }
    #[inline(always)]
    fn select(self, a: Self, b: Self) -> Self {
        self.and(a).or(self.map(|m| !m).and(b))
    }
    #[inline(always)]
    fn shl<const N: u32>(self) -> Self {
        self.map(|a| a << N)
    }
    #[inline(always)]
    fn shr<const N: u32>(self) -> Self {
        self.map(|a| a >> N)
    }
    #[inline(always)]
    fn rotl<const N: i32>(self) -> Self {
        self.map(|a| a.rotate_left(N as u32))
    }
    #[inline(always)]
    fn swap_bytes(self) -> Self {
        self.map(u64::swap_bytes)
    }
    #[inline(always)]
    fn mul_low(self, other: Self) -> Self {
        self.zip(other, u64::wrapping_mul)
    }
    #[inline(always)]
    fn madd_low(self, a: Self, b: Self) -> Self {
        self.add(a.zip(b, |a, b| product_52(a, b) as u64 & LOW_52))
    }
    #[inline(always)]
    fn madd_high(self, a: Self, b: Self) -> Self {
        self.add(a.zip(b, |a, b| (product_52(a, b) >> 52) as u64))
    }
    #[inline(always)]
    fn at_most(self, other: Self) -> u8 {
        (0..8).fold(0, |mask, i| mask | u8::from(self.0[i] <= other.0[i]) << i)
    }
}

#[cfg(target_arch = "x86_64")]
pub use avx512::Avx512;

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::Vector;
    use std::arch::x86_64::*;

    /// Only used inside functions that enable AVX-512 F, BW, DQ and IFMA after `available()`.
    #[derive(Clone, Copy)]
    pub struct Avx512(__m512i);

    impl Avx512 {
        pub fn available() -> bool {
            is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512dq")
                && is_x86_feature_detected!("avx512ifma")
        }
    }

    /// SAFETY: see `Avx512`; the caller of the search has checked `available()`.
    macro_rules! op {
        ($e:expr) => {
            Self(unsafe { $e })
        };
    }

    impl Vector for Avx512 {
        #[inline(always)]
        fn splat(value: u64) -> Self {
            op!(_mm512_set1_epi64(value as i64))
        }
        #[inline(always)]
        fn load(lanes: &[u64; 8]) -> Self {
            op!(_mm512_loadu_si512(lanes.as_ptr().cast()))
        }
        #[inline(always)]
        fn store(self) -> [u64; 8] {
            let mut lanes = [0; 8];
            // SAFETY: as above, and `lanes` holds 64 bytes.
            unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast(), self.0) };
            lanes
        }
        #[inline(always)]
        fn add(self, other: Self) -> Self {
            op!(_mm512_add_epi64(self.0, other.0))
        }
        #[inline(always)]
        fn sub(self, other: Self) -> Self {
            op!(_mm512_sub_epi64(self.0, other.0))
        }
        #[inline(always)]
        fn and(self, other: Self) -> Self {
            op!(_mm512_and_si512(self.0, other.0))
        }
        #[inline(always)]
        fn or(self, other: Self) -> Self {
            op!(_mm512_or_si512(self.0, other.0))
        }
        #[inline(always)]
        fn xor(self, other: Self) -> Self {
            op!(_mm512_xor_si512(self.0, other.0))
        }
        #[inline(always)]
        fn xor3(self, b: Self, c: Self) -> Self {
            op!(_mm512_ternarylogic_epi64::<0x96>(self.0, b.0, c.0))
        }
        #[inline(always)]
        fn chi(self, b: Self, c: Self) -> Self {
            op!(_mm512_ternarylogic_epi64::<0xd2>(self.0, b.0, c.0))
        }
        #[inline(always)]
        fn select(self, a: Self, b: Self) -> Self {
            op!(_mm512_ternarylogic_epi64::<0xca>(self.0, a.0, b.0))
        }
        #[inline(always)]
        fn shl<const N: u32>(self) -> Self {
            op!(_mm512_slli_epi64::<N>(self.0))
        }
        #[inline(always)]
        fn shr<const N: u32>(self) -> Self {
            op!(_mm512_srli_epi64::<N>(self.0))
        }
        #[inline(always)]
        fn rotl<const N: i32>(self) -> Self {
            op!(_mm512_rol_epi64::<N>(self.0))
        }
        #[inline(always)]
        fn swap_bytes(self) -> Self {
            op!(_mm512_shuffle_epi8(
                self.0,
                _mm512_set4_epi32(0x08090a0b, 0x0c0d0e0f, 0x00010203, 0x04050607),
            ))
        }
        #[inline(always)]
        fn mul_low(self, other: Self) -> Self {
            op!(_mm512_mullo_epi64(self.0, other.0))
        }
        #[inline(always)]
        fn madd_low(self, a: Self, b: Self) -> Self {
            op!(_mm512_madd52lo_epu64(self.0, a.0, b.0))
        }
        #[inline(always)]
        fn madd_high(self, a: Self, b: Self) -> Self {
            op!(_mm512_madd52hi_epu64(self.0, a.0, b.0))
        }
        #[inline(always)]
        fn at_most(self, other: Self) -> u8 {
            // SAFETY: as above.
            unsafe { _mm512_cmple_epu64_mask(self.0, other.0) }
        }
    }
}
