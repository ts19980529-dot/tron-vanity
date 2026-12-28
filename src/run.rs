//! The wanted pattern: the last `n` characters of the address are all the same.
//!
//! Base58 digits are the base-58 digits of the 25-byte payload read as an integer `N`. The last `n`
//! digits all equal `c` exactly when `N mod 58^n == c * (58^n - 1) / 57`, so no encoding is needed.

use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run(u32);

impl Run {
    pub const MIN: u32 = 2;
    /// `58^9 < 2^56` leaves room for the kernel's byte-by-byte reduction in 64 bits.
    pub const MAX: u32 = 9;

    pub fn new(length: u32) -> Result<Self> {
        ensure!(
            (Self::MIN..=Self::MAX).contains(&length),
            "run length must be {} to {}",
            Self::MIN,
            Self::MAX
        );
        Ok(Self(length))
    }

    /// Matches every address, to observe what reaches the final check.
    #[cfg(all(test, feature = "cpu"))]
    pub(crate) const ANY: Self = Self(1);

    pub fn length(self) -> u32 {
        self.0
    }

    pub fn modulus(self) -> u64 {
        58u64.pow(self.0)
    }

    /// `111...1` in base 58. `N mod modulus` is a multiple of this exactly when the run matches.
    pub fn repunit(self) -> u64 {
        (self.modulus() - 1) / 57
    }

    /// One address in this many matches on average.
    pub fn expected_attempts(self) -> u64 {
        58u64.pow(self.0 - 1)
    }

    /// Applies the modular rule to a payload with its checksum.
    pub fn matches_payload(self, payload: &[u8; 25]) -> bool {
        let modulus = u128::from(self.modulus());
        let remainder = payload.chunks(8).fold(0u128, |r, chunk| {
            let value = chunk.iter().fold(0u128, |v, b| v << 8 | u128::from(*b));
            (r << (8 * chunk.len()) | value) % modulus
        });
        remainder % u128::from(self.repunit()) == 0
    }

    /// Checks an encoded address directly, independently of the modular shortcut.
    pub fn matches(self, address: &str) -> bool {
        let bytes = address.as_bytes();
        let n = self.0 as usize;
        bytes.len() >= n && {
            let tail = &bytes[bytes.len() - n..];
            tail.iter().all(|b| *b == tail[0])
        }
    }
}
