//! TRON addresses: `0x41 || keccak256(x || y)[12..32]`, encoded as Base58Check.

use k256::elliptic_curve::sec1::ToSec1Point;
use k256::{AffinePoint, ProjectivePoint};
use sha2::{Digest, Sha256};
use sha3::Keccak256;

pub const PREFIX: u8 = 0x41;

/// The 20-byte account hash that Ethereum and TRON share.
pub fn hash20(point: &ProjectivePoint) -> [u8; 20] {
    let encoded = AffinePoint::from(*point).to_sec1_point(false);
    let digest = Keccak256::digest(&encoded.as_bytes()[1..]);
    digest[12..].try_into().expect("20 bytes")
}

/// Prefix, account hash and checksum: the 25 bytes that Base58 encodes.
pub fn payload(hash: &[u8; 20]) -> [u8; 25] {
    let mut out = [0u8; 25];
    out[0] = PREFIX;
    out[1..21].copy_from_slice(hash);
    let checksum = Sha256::digest(Sha256::digest(&out[..21]));
    out[21..].copy_from_slice(&checksum[..4]);
    out
}

pub fn encode(hash: &[u8; 20]) -> String {
    bs58::encode(payload(hash)).into_string()
}
