//! secp256k1 field elements in eight lanes, as five 52-bit limbs.
//!
//! Limbs are always below 2^52. Products have a top limb of at most 2^48; differences stay below
//! 2^51 there, which `mul` accepts. Only `canonical` gives the unique value below p.
//!
//! Closures and array helpers do not inherit the caller's instruction set, so this code, like the
//! rest of the hot path, uses plain loops and `#[inline(always)]` functions.

#![allow(clippy::needless_range_loop)]

use super::vector::Vector;

const LIMB: u64 = (1 << 52) - 1;
const TOP: u64 = (1 << 48) - 1;
/// 2^256 mod p and 2^260 mod p.
const FOLD_256: u64 = 0x1_0000_03d1;
const FOLD_260: u64 = FOLD_256 << 4;
const P: [u64; 5] = [0xf_fffe_ffff_fc2f, LIMB, LIMB, LIMB, TOP];

#[derive(Clone, Copy)]
pub struct Field<V>(pub [V; 5]);

pub type Limbs = [u64; 5];

pub fn limbs_from_be_bytes(bytes: &[u8; 32]) -> Limbs {
    let word = |i: usize| u64::from_be_bytes(bytes[i..i + 8].try_into().expect("8 bytes"));
    let (w3, w2, w1, w0) = (word(0), word(8), word(16), word(24));
    [
        w0 & LIMB,
        (w0 >> 52 | w1 << 12) & LIMB,
        (w1 >> 40 | w2 << 24) & LIMB,
        (w2 >> 28 | w3 << 36) & LIMB,
        w3 >> 16,
    ]
}

impl<V: Vector> Field<V> {
    #[inline(always)]
    pub fn splat(limbs: &Limbs) -> Self {
        Self([
            V::splat(limbs[0]),
            V::splat(limbs[1]),
            V::splat(limbs[2]),
            V::splat(limbs[3]),
            V::splat(limbs[4]),
        ])
    }

    #[inline(always)]
    pub fn one() -> Self {
        Self::splat(&[1, 0, 0, 0, 0])
    }

    #[inline(always)]
    fn carried(mut r: [V; 5]) -> Self {
        let mask = V::splat(LIMB);
        for i in 0..4 {
            r[i + 1] = r[i + 1].add(r[i].shr::<52>());
            r[i] = r[i].and(mask);
        }
        Self(r)
    }

    /// `self - other`, where `other` is a product or canonical.
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        let mut r = self.0;
        for i in 0..5 {
            r[i] = r[i].add(V::splat(2 * P[i])).sub(other.0[i]);
        }
        Self::carried(r)
    }

    /// `self - a - b`, where `a` and `b` are products or canonical.
    #[inline(always)]
    pub fn sub2(self, a: Self, b: Self) -> Self {
        let mut r = self.0;
        for i in 0..5 {
            r[i] = r[i].add(V::splat(4 * P[i])).sub(a.0[i].add(b.0[i]));
        }
        Self::carried(r)
    }

    /// `-a - b` under the same conditions.
    #[inline(always)]
    pub fn neg_sum(a: Self, b: Self) -> Self {
        Self([V::splat(0); 5]).sub2(a, b)
    }

    #[inline(always)]
    pub fn mul(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        let mut r = [V::splat(0); 10];
        for i in 0..5 {
            for j in 0..5 {
                r[i + j] = r[i + j].madd_low(a[i], b[j]);
                r[i + j + 1] = r[i + j + 1].madd_high(a[i], b[j]);
            }
        }
        Self::reduce(r)
    }

    #[inline(always)]
    pub fn square(self) -> Self {
        let a = self.0;
        let mut r = [V::splat(0); 10];
        for i in 0..5 {
            for j in i + 1..5 {
                r[i + j] = r[i + j].madd_low(a[i], a[j]);
                r[i + j + 1] = r[i + j + 1].madd_high(a[i], a[j]);
            }
        }
        for i in 0..5 {
            r[2 * i] = r[2 * i].add(r[2 * i]).madd_low(a[i], a[i]);
            r[2 * i + 1] = r[2 * i + 1].add(r[2 * i + 1]).madd_high(a[i], a[i]);
        }
        Self::reduce(r)
    }

    /// Reduces ten columns, each below 2^56, of a value below 2^520.
    #[inline(always)]
    fn reduce(mut r: [V; 10]) -> Self {
        let mask = V::splat(LIMB);
        for i in 0..9 {
            r[i + 1] = r[i + 1].add(r[i].shr::<52>());
            r[i] = r[i].and(mask);
        }
        let fold = V::splat(FOLD_260);
        let mut low = [r[0], r[1], r[2], r[3], r[4], V::splat(0)];
        for i in 0..5 {
            low[i] = low[i].madd_low(r[5 + i], fold);
            low[i + 1] = low[i + 1].madd_high(r[5 + i], fold);
        }
        for i in 0..5 {
            low[i + 1] = low[i + 1].add(low[i].shr::<52>());
            low[i] = low[i].and(mask);
        }
        // Everything from bit 256 up, now below 2^42, is folded once more.
        let high = low[4].shr::<48>().add(low[5].shl::<4>());
        let fold = V::splat(FOLD_256);
        Self::carried([
            low[0].madd_low(high, fold),
            low[1].madd_high(high, fold),
            low[2],
            low[3],
            low[4].and(V::splat(TOP)),
        ])
    }

    /// The representative below p.
    #[inline(always)]
    pub fn canonical(self) -> Self {
        let top = V::splat(TOP);
        let mut r = self.0;
        r[0] = r[0].madd_low(r[4].shr::<48>(), V::splat(FOLD_256));
        r[4] = r[4].and(top);
        let r = Self::carried(r);
        // r + 2^256 - p reaches 2^256 exactly when r >= p.
        let mut q = r.0;
        q[0] = q[0].add(V::splat(FOLD_256));
        let mut q = Self::carried(q).0;
        let reached = V::splat(0).sub(q[4].shr::<48>());
        q[4] = q[4].and(top);
        for i in 0..5 {
            q[i] = reached.select(q[i], r.0[i]);
        }
        Self(q)
    }

    #[inline(always)]
    fn square_times(self, count: usize) -> Self {
        let mut r = self;
        for _ in 0..count {
            r = r.square();
        }
        r
    }

    /// `self^(p - 2)`. Zero maps to zero.
    #[inline(always)]
    pub fn invert(self) -> Self {
        // xN = self^(2^N - 1), as in libsecp256k1.
        let x2 = self.square().mul(self);
        let x3 = x2.square().mul(self);
        let x6 = x3.square_times(3).mul(x3);
        let x9 = x6.square_times(3).mul(x3);
        let x11 = x9.square_times(2).mul(x2);
        let x22 = x11.square_times(11).mul(x11);
        let x44 = x22.square_times(22).mul(x22);
        let x88 = x44.square_times(44).mul(x44);
        let x176 = x88.square_times(88).mul(x88);
        let x220 = x176.square_times(44).mul(x44);
        let x223 = x220.square_times(3).mul(x3);
        x223.square_times(23)
            .mul(x22)
            .square_times(5)
            .mul(self)
            .square_times(3)
            .mul(x2)
            .square_times(2)
            .mul(self)
    }

    /// Four 64-bit words, most significant first, of a canonical value.
    #[inline(always)]
    pub fn words(self) -> [V; 4] {
        let l = self.0;
        [
            l[3].shr::<36>().or(l[4].shl::<16>()),
            l[2].shr::<24>().or(l[3].shl::<28>()),
            l[1].shr::<12>().or(l[2].shl::<40>()),
            l[0].or(l[1].shl::<52>()),
        ]
    }
}
