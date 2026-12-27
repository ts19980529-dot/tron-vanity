//! The seed key on disk: 64 hex characters in a passphrase-encrypted age file.
//!
//! `age -d seed.age` with the reference tool opens it, so the key does not depend on this program.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;

use age::secrecy::SecretString;
use anyhow::{Context, Result, anyhow};
use zeroize::Zeroizing;

use crate::key::SecretKey;

pub fn encrypt(key: &SecretKey, passphrase: SecretString) -> Result<Vec<u8>> {
    let recipient = age::scrypt::Recipient::new(passphrase);
    age::encrypt(&recipient, key.to_hex().as_bytes()).context("encrypting the seed key")
}

pub fn decrypt(data: &[u8], passphrase: SecretString) -> Result<SecretKey> {
    let identity = age::scrypt::Identity::new(passphrase);
    let plain = Zeroizing::new(
        age::decrypt(&identity, data)
            .map_err(|e| anyhow!("cannot decrypt the seed file (wrong passphrase?): {e}"))?,
    );
    SecretKey::from_hex(std::str::from_utf8(&plain).context("seed file is not text")?)
}

/// Creates the file readable by its owner only. Never overwrites an existing seed.
pub fn write_new(path: &Path, data: &[u8]) -> Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file: File = options
        .open(path)
        .with_context(|| format!("creating {} (existing files are kept)", path.display()))?;
    file.write_all(data)?;
    file.sync_all()?;
    Ok(())
}
