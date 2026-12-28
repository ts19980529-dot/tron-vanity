//! Split-key TRON vanity address generator.
//!
//! The key machine creates a seed key and publishes only its public key. The search machine looks
//! for an offset such that `seed_public + offset * G` hashes to a wanted address. Adding the offset
//! to the seed key, back on the key machine, gives the private key of that address.

pub mod address;
#[cfg(feature = "cpu")]
pub mod cpu;
#[cfg(any(feature = "cpu", feature = "gpu"))]
pub mod found;
pub mod key;
pub mod run;
#[cfg(feature = "gpu")]
pub mod search;
pub mod seedfile;
