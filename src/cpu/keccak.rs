//! Keccak-256 of eight 64-byte messages at once.

#![allow(clippy::needless_range_loop)]

use super::vector::Vector;

#[rustfmt::skip]
const ROUNDS: [u64; 24] = [
    0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
    0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
    0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
];

/// Hashes `x || y`, given as big-endian words, and returns digest bytes 8 to 31 as three
/// big-endian words. The account hash is everything but the first four of those bytes.
#[inline(always)]
pub fn digest_tail<V: Vector>(x: [V; 4], y: [V; 4]) -> [V; 3] {
    let zero = V::splat(0);
    let mut a = [zero; 25];
    for i in 0..4 {
        a[i] = x[i].swap_bytes();
        a[4 + i] = y[i].swap_bytes();
    }
    // Keccak padding for 64 bytes in a 136-byte block.
    a[8] = V::splat(1);
    a[16] = V::splat(1 << 63);

    for constant in ROUNDS {
        let mut c = [zero; 5];
        let mut r = [zero; 5];
        for i in 0..5 {
            c[i] = a[i].xor3(a[i + 5], a[i + 10]).xor3(a[i + 15], a[i + 20]);
            r[i] = c[i].rotl::<1>();
        }
        macro_rules! moved {
            ($from:literal, $rotation:literal) => {
                a[$from]
                    .xor3(c[($from + 4) % 5], r[($from + 1) % 5])
                    .rotl::<$rotation>()
            };
        }
        #[rustfmt::skip]
        let b = [
            moved!(0, 0), moved!(6, 44), moved!(12, 43), moved!(18, 21), moved!(24, 14),
            moved!(3, 28), moved!(9, 20), moved!(10, 3), moved!(16, 45), moved!(22, 61),
            moved!(1, 1), moved!(7, 6), moved!(13, 25), moved!(19, 8), moved!(20, 18),
            moved!(4, 27), moved!(5, 36), moved!(11, 10), moved!(17, 15), moved!(23, 56),
            moved!(2, 62), moved!(8, 55), moved!(14, 39), moved!(15, 41), moved!(21, 2),
        ];
        for row in 0..5 {
            for i in 0..5 {
                a[row * 5 + i] =
                    b[row * 5 + i].chi(b[row * 5 + (i + 1) % 5], b[row * 5 + (i + 2) % 5]);
            }
        }
        a[0] = a[0].xor(V::splat(constant));
    }
    [a[1].swap_bytes(), a[2].swap_bytes(), a[3].swap_bytes()]
}
