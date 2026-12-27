//! Seed keys, offsets and their sum.

use anyhow::{Context, Result, anyhow, ensure};
use k256::elliptic_curve::PrimeField;
use k256::elliptic_curve::sec1::ToSec1Point;
use k256::{AffinePoint, FieldBytes, ProjectivePoint, PublicKey, Scalar};
use zeroize::Zeroizing;

/// A 32-byte private key that is wiped on drop and never printed by `Debug`.
pub struct SecretKey(Zeroizing<[u8; 32]>);

impl SecretKey {
    pub fn generate() -> Result<Self> {
        let mut bytes = Zeroizing::new([0u8; 32]);
        loop {
            getrandom::fill(&mut *bytes).map_err(|e| anyhow!("system random source: {e}"))?;
            // Rejection keeps the key uniform; a retry happens about once in 2^128 draws.
            if let Ok(key) = Self::from_bytes(&bytes) {
                return Ok(key);
            }
        }
    }

    pub fn from_bytes(bytes: &[u8; 32]) -> Result<Self> {
        let scalar = scalar_from_bytes(bytes)?;
        ensure!(scalar != Scalar::ZERO, "private key is zero");
        Ok(Self(Zeroizing::new(*bytes)))
    }

    pub fn from_hex(text: &str) -> Result<Self> {
        let mut bytes = Zeroizing::new([0u8; 32]);
        hex::decode_to_slice(text.trim(), &mut *bytes)
            .map_err(|_| anyhow!("private key must be 64 hex characters"))?;
        Self::from_bytes(&bytes)
    }

    pub fn to_hex(&self) -> Zeroizing<String> {
        Zeroizing::new(hex::encode(*self.0))
    }

    pub fn public_point(&self) -> ProjectivePoint {
        ProjectivePoint::GENERATOR * self.scalar()
    }

    /// `self + offset` modulo the curve order.
    pub fn add_offset(&self, offset: &Offset) -> Result<Self> {
        let sum = self.scalar() + offset.0;
        let mut bytes = Zeroizing::new([0u8; 32]);
        bytes.copy_from_slice(&sum.to_repr());
        Self::from_bytes(&bytes)
    }

    fn scalar(&self) -> Scalar {
        scalar_from_bytes(&self.0).expect("validated on construction")
    }
}

/// The public result of a search. It is worthless without the seed key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offset(Scalar);

impl Offset {
    pub fn from_bytes(bytes: &[u8; 32]) -> Result<Self> {
        Ok(Self(scalar_from_bytes(bytes)?))
    }

    pub fn from_hex(text: &str) -> Result<Self> {
        let mut bytes = [0u8; 32];
        hex::decode_to_slice(text.trim(), &mut bytes)
            .map_err(|_| anyhow!("offset must be 64 hex characters"))?;
        Self::from_bytes(&bytes)
    }

    pub fn to_hex(self) -> String {
        hex::encode(self.0.to_repr())
    }

    /// Public key of the found address, computed without any private key.
    pub fn apply(self, seed_public: &ProjectivePoint) -> ProjectivePoint {
        *seed_public + ProjectivePoint::GENERATOR * self.0
    }
}

pub fn public_key_to_hex(point: &ProjectivePoint) -> String {
    hex::encode(AffinePoint::from(*point).to_sec1_point(true).as_bytes())
}

/// Accepts a compressed or uncompressed SEC1 public key. A 64-character private key is refused.
pub fn public_key_from_hex(text: &str) -> Result<ProjectivePoint> {
    let bytes = hex::decode(text.trim()).context("public key must be hex")?;
    ensure!(
        bytes.len() == 33 || bytes.len() == 65,
        "expected a 66- or 130-character public key; never pass a private key here"
    );
    let key = PublicKey::from_sec1_bytes(&bytes).map_err(|_| anyhow!("invalid public key"))?;
    Ok(key.to_projective())
}

fn scalar_from_bytes(bytes: &[u8; 32]) -> Result<Scalar> {
    Option::from(Scalar::from_repr(FieldBytes::from(*bytes)))
        .ok_or_else(|| anyhow!("value is not below the curve order"))
}
