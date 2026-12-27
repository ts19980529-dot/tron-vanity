use age::secrecy::SecretString;
use tron_vanity::address::{encode, hash20, payload};
use tron_vanity::key::{Offset, SecretKey, public_key_from_hex, public_key_to_hex};
use tron_vanity::run::Run;
use tron_vanity::seedfile;

/// Vectors come from unrelated Python libraries, see generate_vectors.py.
#[test]
fn split_key_agrees_with_independent_implementation() {
    let mut checked = 0;
    for line in include_str!("vectors.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let [seed, offset, final_key, address] =
            line.split(' ').collect::<Vec<_>>().try_into().unwrap();
        let seed = SecretKey::from_hex(seed).unwrap();
        let offset = Offset::from_hex(offset).unwrap();

        let combined = seed.add_offset(&offset).unwrap();
        assert_eq!(*combined.to_hex(), final_key);
        assert_eq!(encode(&hash20(&combined.public_point())), address);
        // The search machine reaches the same address from the public key alone.
        let public = public_key_from_hex(&public_key_to_hex(&seed.public_point())).unwrap();
        assert_eq!(encode(&hash20(&offset.apply(&public))), address);
        checked += 1;
    }
    assert_eq!(checked, 203);
}

#[test]
fn modular_rule_equals_encoded_tail() {
    let mut matches = 0;
    for i in 0..200_000u32 {
        let mut hash = [0u8; 20];
        hash[..4].copy_from_slice(&i.to_be_bytes());
        let text = encode(&hash);
        for length in 2..=4 {
            let run = Run::new(length).unwrap();
            let remainder = payload(&hash).iter().fold(0u64, |r, b| {
                ((u128::from(r) << 8 | u128::from(*b)) % u128::from(run.modulus())) as u64
            });
            assert_eq!(remainder % run.repunit() == 0, run.matches(&text), "{text}");
            matches += u32::from(run.matches(&text));
        }
    }
    assert!(
        matches > 3000,
        "the test must see real matches, saw {matches}"
    );
}

#[test]
fn run_limits() {
    assert!(Run::new(1).is_err() && Run::new(10).is_err());
    let run = Run::new(8).unwrap();
    assert!(run.matches("Tabcxxxxxxxx") && !run.matches("Tabcxxxxxxxy") && !run.matches("xxxx"));
    assert_eq!(run.expected_attempts(), 2_207_984_167_552);
}

#[test]
fn rejects_bad_keys() {
    let order = "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141";
    assert!(SecretKey::from_hex(order).is_err());
    assert!(SecretKey::from_hex(&"0".repeat(64)).is_err());
    assert!(SecretKey::from_hex("12").is_err());
    let one = format!("{:064x}", 1);
    // A private key pasted as a public key must be refused.
    assert!(public_key_from_hex(&one).is_err());
    // seed + offset = 0 has no address.
    let minus_one = "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364140";
    let seed = SecretKey::from_hex(&one).unwrap();
    assert!(
        seed.add_offset(&Offset::from_hex(minus_one).unwrap())
            .is_err()
    );
}

#[test]
fn generated_keys_differ() {
    let (a, b) = (
        SecretKey::generate().unwrap(),
        SecretKey::generate().unwrap(),
    );
    assert_ne!(*a.to_hex(), *b.to_hex());
}

#[test]
fn seed_file_round_trip() {
    let pass = |s: &str| SecretString::from(s);
    let key = SecretKey::generate().unwrap();
    let data = seedfile::encrypt(&key, pass("correct horse battery")).unwrap();
    assert!(!data.windows(64).any(|w| w == key.to_hex().as_bytes()));
    let opened = seedfile::decrypt(&data, pass("correct horse battery")).unwrap();
    assert_eq!(*opened.to_hex(), *key.to_hex());
    assert!(seedfile::decrypt(&data, pass("wrong")).is_err());

    let path = std::env::temp_dir().join(format!("tron-vanity-{}.age", std::process::id()));
    seedfile::write_new(&path, &data).unwrap();
    assert!(
        seedfile::write_new(&path, b"other").is_err(),
        "must not overwrite"
    );
    assert_eq!(std::fs::read(&path).unwrap(), data);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
    std::fs::remove_file(path).unwrap();
}
