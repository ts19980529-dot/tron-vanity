//! A match reported by a search engine, confirmed independently of that engine.

use anyhow::{Result, ensure};
use k256::ProjectivePoint;

use crate::address;
use crate::key::Offset;
use crate::run::Run;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub address: String,
    pub offset: Offset,
}

impl Found {
    /// Recomputes the address with the `k256` curve implementation.
    pub fn confirm(run: Run, seed_public: &ProjectivePoint, offset: Offset) -> Result<Self> {
        let address = address::encode(&address::hash20(&offset.apply(seed_public)));
        ensure!(
            run.matches(&address),
            "the search reported a match that does not verify; do not trust this device or driver"
        );
        Ok(Self { address, offset })
    }
}

/// What the command line needs from a search engine.
pub trait Engine {
    /// Searches for about a quarter second and returns the matches.
    fn step(&mut self) -> Result<Vec<Found>>;
    /// Addresses tried so far.
    fn attempts(&self) -> u64;
}
