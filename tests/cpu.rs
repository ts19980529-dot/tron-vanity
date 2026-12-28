#![cfg(feature = "cpu")]

use std::collections::BTreeSet;

use k256::ProjectivePoint;
use tron_vanity::address::{encode, hash20};
use tron_vanity::cpu::CpuSearcher;
use tron_vanity::found::Engine;
use tron_vanity::key::{Offset, SecretKey};
use tron_vanity::run::Run;

const LANES: usize = 8;

fn check_exhaustively(length: u32, base: [u64; 4], portable: bool) -> usize {
    let seed = SecretKey::from_hex(&"7c".repeat(32)).unwrap();
    let public = seed.public_point();
    let run = Run::new(length).unwrap();
    let mut searcher = CpuSearcher::with_base(public, run, 2, base, portable).unwrap();
    if searcher.is_accelerated() == portable {
        eprintln!("SKIPPED: no AVX-512 IFMA on this machine");
        return usize::MAX;
    }

    // Two batches also cover state carried from one batch to the next.
    let mut reported = searcher.run_batch(2).unwrap();
    reported.extend(searcher.run_batch(1).unwrap());
    let total = searcher.attempts();
    assert_eq!(total, searcher.attempts_per_group() * 3);

    // Walk every tested offset on the host with an unrelated curve and hash implementation.
    let lanes = 2 * LANES;
    let mut expected = BTreeSet::new();
    for lane in 0..lanes {
        let mut point: ProjectivePoint = searcher.offset_at(lane, 0).apply(&public);
        for index in 0..total / lanes as u64 {
            let address = encode(&hash20(&point));
            if run.matches(&address) {
                expected.insert((address, searcher.offset_at(lane, index).to_hex()));
            }
            point += ProjectivePoint::GENERATOR;
        }
    }
    let count = reported.len();
    let reported: BTreeSet<_> = reported
        .into_iter()
        .map(|f| (f.address, f.offset.to_hex()))
        .collect();
    assert_eq!(reported.len(), count, "duplicate matches");
    assert_eq!(reported, expected);

    for (address, offset) in reported.iter().take(20) {
        let key = seed.add_offset(&Offset::from_hex(offset).unwrap()).unwrap();
        assert_eq!(&encode(&hash20(&key.public_point())), address);
    }
    count
}

/// 49,200 addresses for each case: about 850 runs of two and 15 runs of three.
fn check_all(portable: bool) {
    let base = [
        0x0123_4567_89ab_cdef,
        0xfedc_ba98_7654_3210,
        0x0f1e_2d3c_4b5a_6978,
        0x7f00_1234_5678,
    ];
    assert!(check_exhaustively(2, base, portable) > 700);
    assert!(check_exhaustively(3, base, portable) > 3);
    // Offsets that carry through every word.
    let base = [u64::MAX - 700, u64::MAX, u64::MAX, 5];
    assert!(check_exhaustively(2, base, portable) > 700);
}

#[test]
fn portable_search_finds_every_match_and_nothing_else() {
    check_all(true);
}

#[test]
fn accelerated_search_finds_every_match_and_nothing_else() {
    check_all(false);
}

#[test]
fn rejects_bad_parameters() {
    let public = ProjectivePoint::GENERATOR;
    let run = Run::new(8).unwrap();
    assert!(CpuSearcher::new(public, run, 0).is_err());
    assert!(CpuSearcher::with_base(public, run, 1, [0, 0, 0, 1 << 48], true).is_err());
}
