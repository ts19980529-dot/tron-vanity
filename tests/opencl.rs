//! Needs any OpenCL device; a CPU runtime such as PoCL is enough.
#![cfg(feature = "gpu")]

use std::collections::BTreeSet;
use std::sync::Mutex;

use k256::elliptic_curve::group::GroupEncoding;
use k256::{AffinePoint, ProjectivePoint};
use tron_vanity::address::{encode, hash20};
use tron_vanity::found::Engine;
use tron_vanity::key::SecretKey;
use tron_vanity::run::Run;
use tron_vanity::search::Searcher;

const MULTIPLE: usize = 64;

/// PoCL 5 crashes or reports no devices when several threads initialize it at once.
static OPENCL: Mutex<()> = Mutex::new(());

fn check_exhaustively(length: u32, rounds: u32, base: [u64; 4]) -> usize {
    let _guard = OPENCL.lock().unwrap_or_else(|e| e.into_inner());
    let seed = SecretKey::from_hex(&"7c".repeat(32)).unwrap();
    let public = seed.public_point();
    let run = Run::new(length).unwrap();
    let mut searcher = Searcher::with_base(0, public, run, MULTIPLE, base).unwrap();

    // Two batches also cover state carried from one batch to the next.
    let mut reported = Vec::new();
    for _ in 0..2 {
        reported.extend(searcher.run_batch(rounds).unwrap());
    }
    let points = searcher.points_per_round();
    assert_eq!(searcher.attempts(), points * u64::from(rounds) * 2);

    // Walk every tested offset on the host: one start point per work item, then plain additions.
    let mut expected = BTreeSet::new();
    for id in 0..points as u32 {
        let mut point: ProjectivePoint = searcher.offset_at(id, 0).apply(&public);
        for round in 0..u64::from(rounds) * 2 {
            let address = encode(&hash20(&point));
            if run.matches(&address) {
                expected.insert((address, searcher.offset_at(id, round).to_hex()));
            }
            point += ProjectivePoint::GENERATOR;
        }
        if id == 0 {
            let last = searcher.offset_at(id, u64::from(rounds) * 2).apply(&public);
            assert_eq!(
                AffinePoint::from(last).to_bytes(),
                AffinePoint::from(point).to_bytes()
            );
        }
    }
    let count = reported.len();
    let reported: BTreeSet<_> = reported
        .into_iter()
        .map(|f| (f.address, f.offset.to_hex()))
        .collect();
    assert_eq!(reported.len(), count, "duplicate matches");
    assert_eq!(reported, expected);

    for (address, offset) in &reported {
        let offset = tron_vanity::key::Offset::from_hex(offset).unwrap();
        let key = seed.add_offset(&offset).unwrap();
        assert_eq!(&encode(&hash20(&key.public_point())), address);
    }
    count
}

#[test]
fn finds_every_match_and_nothing_else() {
    let base = [
        0x0123_4567_89ab_cdef,
        0xfedc_ba98_7654_3210,
        0x0f1e_2d3c_4b5a_6978,
        0x7f00_1234_5678,
    ];
    // About 98k addresses: some 1700 runs of two, 29 runs of three.
    assert!(check_exhaustively(2, 3, base) > 1500);
    assert!(check_exhaustively(3, 3, base) > 10);
}

#[test]
fn offset_carries_across_words() {
    let base = [u64::MAX - 3, u64::MAX, u64::MAX, 5];
    assert!(check_exhaustively(2, 3, base) > 1500);
}
