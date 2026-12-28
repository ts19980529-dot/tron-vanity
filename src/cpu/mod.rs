//! CPU search with eight-lane vectors. Works on public data only.
//!
//! Each lane walks its own range of offsets. A group covers `center + d` for `-HALF <= d <= HALF`:
//! `P + dG` and `P - dG` share one inverse, and one inversion serves the whole group.
//!
//! Hashing for the checksum is skipped for almost every address. With `N` the payload integer whose
//! checksum bytes are zero, a run of `n` characters needs `N + checksum = c * (58^n - 1) / 57`
//! modulo `M = 58^n`, so `-57 N / M` modulo 1 must lie in `[0, 57 * 2^32 / M]`. For a run of eight
//! that keeps one address in 500, and only those are hashed with SHA-256.

mod field;
mod keccak;
mod vector;

use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, ensure};
use k256::elliptic_curve::sec1::ToSec1Point;
use k256::{AffinePoint, ProjectivePoint, Scalar};

use crate::address;
use crate::found::{Engine, Found};
use crate::key::Offset;
use crate::run::Run;
use field::{Field, Limbs};
use vector::{Portable, Vector};

const LANES: usize = 8;
const HALF: usize = 512;
const STEP: u64 = 2 * HALF as u64 + 1;
const BATCH_TARGET: Duration = Duration::from_millis(250);

type Point = [Limbs; 2];
/// `[coordinate][limb][lane]`
type Centers = [[[u64; LANES]; 5]; 2];

/// Constants of the filter, as 64-bit fractions of one.
#[derive(Clone, Copy)]
struct Filter {
    /// `57 * 0x41 * 2^192 / M`
    prefix: u64,
    /// `57 * 2^(160 - 32 i) / M` for the five words of the account hash.
    words: [u64; 5],
    bound: u64,
}

impl Filter {
    fn new(run: Run) -> Self {
        let m = u128::from(run.modulus());
        let fraction = |factor: u128, power: u32| {
            let residue = (0..power).fold(factor % m, |r, _| r * 2 % m);
            ((residue << 64) / m) as u64
        };
        // Rounding the constants down loses less than 5 * 2^32 + 1 in total.
        let window = ((57u128 << 96) / m).saturating_add(1 << 35);
        Self {
            prefix: fraction(57 * u128::from(address::PREFIX), 192),
            words: std::array::from_fn(|i| fraction(57, 160 - 32 * i as u32)),
            bound: u64::try_from(window).unwrap_or(u64::MAX),
        }
    }

    /// One bit per lane that may match. Never drops a match.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    fn candidates<V: Vector>(&self, tail: [V; 3]) -> u8 {
        let low = V::splat(0xffff_ffff);
        let words = [
            tail[0].and(low),
            tail[1].shr::<32>(),
            tail[1].and(low),
            tail[2].shr::<32>(),
            tail[2].and(low),
        ];
        let mut sum = V::splat(self.prefix);
        for i in 0..5 {
            sum = sum.add(words[i].mul_low(V::splat(self.words[i])));
        }
        V::splat(0).sub(sum).at_most(V::splat(self.bound))
    }
}

struct Worker {
    centers: Centers,
    groups_done: u64,
}

struct Hit {
    lane: usize,
    /// Distance from the first offset of the lane.
    index: u64,
}

pub struct CpuSearcher {
    seed_public: ProjectivePoint,
    run: Run,
    filter: Filter,
    base: [u64; 4],
    table: Vec<Point>,
    workers: Vec<Worker>,
    portable: bool,
    batch: u64,
}

impl CpuSearcher {
    pub fn new(seed_public: ProjectivePoint, run: Run, threads: usize) -> Result<Self> {
        let mut random = [0u8; 32];
        getrandom::fill(&mut random).map_err(|e| anyhow!("system random source: {e}"))?;
        let mut base = [0u64; 4];
        for (word, bytes) in base.iter_mut().zip(random.as_chunks().0) {
            *word = u64::from_le_bytes(*bytes);
        }
        base[3] >>= 16;
        Self::with_base(seed_public, run, threads, base, false)
    }

    /// `base` is the first offset to try, least significant word first. `portable` avoids
    /// AVX-512 even where the processor has it.
    pub fn with_base(
        seed_public: ProjectivePoint,
        run: Run,
        threads: usize,
        base: [u64; 4],
        portable: bool,
    ) -> Result<Self> {
        ensure!((1..=1024).contains(&threads), "threads must be 1 to 1024");
        ensure!(base[3] < 1 << 48, "base offset is too large");
        let mut searcher = Self {
            seed_public,
            run,
            filter: Filter::new(run),
            base,
            table: table(),
            workers: Vec::new(),
            portable: portable || !accelerated(),
            batch: 1,
        };
        for worker in 0..threads {
            let mut centers = [[[0; LANES]; 5]; 2];
            for lane in 0..LANES {
                let offset = searcher.offset_at(worker * LANES + lane, HALF as u64);
                for (to, from) in centers
                    .iter_mut()
                    .zip(to_point(&offset.apply(&seed_public)))
                {
                    for (limb, value) in to.iter_mut().zip(from) {
                        limb[lane] = value;
                    }
                }
            }
            searcher.workers.push(Worker {
                centers,
                groups_done: 0,
            });
        }
        Ok(searcher)
    }

    /// Whether this processor runs the fast version.
    pub fn is_accelerated(&self) -> bool {
        !self.portable
    }

    pub fn attempts_per_group(&self) -> u64 {
        (self.workers.len() * LANES) as u64 * STEP
    }

    /// The offset `index` places after the start of a lane, counted over all workers.
    pub fn offset_at(&self, lane: usize, index: u64) -> Offset {
        let mut words = self.base;
        words[3] += lane as u64;
        let mut carry = index;
        for word in &mut words {
            let (sum, overflow) = word.overflowing_add(carry);
            *word = sum;
            carry = u64::from(overflow);
        }
        let mut bytes = [0u8; 32];
        for (chunk, word) in bytes.as_chunks_mut().0.iter_mut().zip(words.iter().rev()) {
            *chunk = word.to_be_bytes();
        }
        Offset::from_bytes(&bytes).expect("below 2^241")
    }

    /// Runs `groups` groups in every lane of every worker.
    pub fn run_batch(&mut self, groups: u64) -> Result<Vec<Found>> {
        let (table, filter, run, portable) = (&self.table, &self.filter, self.run, self.portable);
        let hits: Vec<(usize, Hit)> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .workers
                .iter_mut()
                .map(|worker| {
                    scope.spawn(move || {
                        #[cfg(target_arch = "x86_64")]
                        if !portable {
                            // SAFETY: `portable` is false only if `accelerated()` returned true.
                            return unsafe { search_avx512(worker, table, filter, run, groups) };
                        }
                        debug_assert!(portable);
                        search::<Portable>(worker, table, filter, run, groups)
                    })
                })
                .collect();
            handles
                .into_iter()
                .enumerate()
                .flat_map(|(i, h)| {
                    let hits = h.join().expect("search thread panicked");
                    hits.into_iter().map(move |hit| (i, hit))
                })
                .collect()
        });
        hits.into_iter()
            .map(|(worker, hit)| {
                let offset = self.offset_at(worker * LANES + hit.lane, hit.index);
                Found::confirm(self.run, &self.seed_public, offset)
            })
            .collect()
    }
}

impl Engine for CpuSearcher {
    fn step(&mut self) -> Result<Vec<Found>> {
        let started = Instant::now();
        let found = self.run_batch(self.batch)?;
        if started.elapsed() < BATCH_TARGET {
            self.batch *= 2;
        }
        Ok(found)
    }

    fn attempts(&self) -> u64 {
        self.workers
            .iter()
            .map(|w| w.groups_done * LANES as u64 * STEP)
            .sum()
    }
}

fn accelerated() -> bool {
    #[cfg(target_arch = "x86_64")]
    return vector::Avx512::available();
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// `G, 2G, ..., HALF * G`, then `STEP * G`, which moves a center to the next group.
fn table() -> Vec<Point> {
    let mut points = Vec::with_capacity(HALF + 1);
    let mut current = ProjectivePoint::GENERATOR;
    for _ in 0..HALF {
        points.push(to_point(&current));
        current += ProjectivePoint::GENERATOR;
    }
    points.push(to_point(&(ProjectivePoint::GENERATOR * Scalar::from(STEP))));
    points
}

fn to_point(point: &ProjectivePoint) -> Point {
    let encoded = AffinePoint::from(*point).to_sec1_point(false);
    let bytes = encoded.as_bytes();
    [&bytes[1..33], &bytes[33..]]
        .map(|b| field::limbs_from_be_bytes(b.try_into().expect("32 bytes")))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512ifma,bmi2,adx")]
unsafe fn search_avx512(
    worker: &mut Worker,
    table: &[Point],
    filter: &Filter,
    run: Run,
    groups: u64,
) -> Vec<Hit> {
    search::<vector::Avx512>(worker, table, filter, run, groups)
}

#[inline(always)]
fn search<V: Vector>(
    worker: &mut Worker,
    table: &[Point],
    filter: &Filter,
    run: Run,
    groups: u64,
) -> Vec<Hit> {
    let mut hits = Vec::new();
    let mut differences = vec![Field::<V>::one(); table.len()];
    let mut products = vec![Field::<V>::one(); table.len()];
    let mut cx = load::<V>(&worker.centers[0]);
    let mut cy = load::<V>(&worker.centers[1]);

    for _ in 0..groups {
        let first = worker.groups_done * STEP;
        test(&mut hits, run, filter, cx, cy, first + HALF as u64);

        // products[i] = differences[0] * ... * differences[i - 1]
        let mut product = Field::one();
        for i in 0..table.len() {
            differences[i] = Field::splat(&table[i][0]).sub(cx);
            products[i] = product;
            product = product.mul(differences[i]);
        }
        let mut inverse = product.invert();

        // The last entry leads to the next center; the others give two addresses each.
        let shared = inverse.mul(products[HALF]);
        inverse = inverse.mul(differences[HALF]);
        let (px, py) = (Field::splat(&table[HALF][0]), Field::splat(&table[HALF][1]));
        let (next_x, next_y) = add(cx, cy, px, py.sub(cy), shared);

        for i in (0..HALF).rev() {
            let shared = inverse.mul(products[i]);
            inverse = inverse.mul(differences[i]);
            let (px, py) = (Field::splat(&table[i][0]), Field::splat(&table[i][1]));
            let (x, y) = add(cx, cy, px, py.sub(cy), shared);
            test(&mut hits, run, filter, x, y, first + (HALF + 1 + i) as u64);
            let (x, y) = add(cx, cy, px, Field::neg_sum(py, cy), shared);
            test(&mut hits, run, filter, x, y, first + (HALF - 1 - i) as u64);
        }

        (cx, cy) = (next_x, next_y);
        worker.groups_done += 1;
    }

    store(cx, &mut worker.centers[0]);
    store(cy, &mut worker.centers[1]);
    hits
}

/// Adds the point with x-coordinate `px` to the center. `rise` is its y minus the center's y, and
/// `inverse` is 1 / (px - cx).
#[inline(always)]
fn add<V: Vector>(
    cx: Field<V>,
    cy: Field<V>,
    px: Field<V>,
    rise: Field<V>,
    inverse: Field<V>,
) -> (Field<V>, Field<V>) {
    let slope = rise.mul(inverse);
    let x = slope.square().sub2(cx, px).canonical();
    let y = slope.mul(cx.sub(x)).sub(cy).canonical();
    (x, y)
}

#[inline(always)]
fn test<V: Vector>(
    hits: &mut Vec<Hit>,
    run: Run,
    filter: &Filter,
    x: Field<V>,
    y: Field<V>,
    index: u64,
) {
    let tail = keccak::digest_tail(x.words(), y.words());
    let mask = filter.candidates(tail);
    if mask != 0 {
        let tail = [tail[0].store(), tail[1].store(), tail[2].store()];
        check(hits, run, mask, &tail, index);
    }
}

#[inline(always)]
fn load<V: Vector>(limbs: &[[u64; LANES]; 5]) -> Field<V> {
    Field([
        V::load(&limbs[0]),
        V::load(&limbs[1]),
        V::load(&limbs[2]),
        V::load(&limbs[3]),
        V::load(&limbs[4]),
    ])
}

#[inline(always)]
fn store<V: Vector>(field: Field<V>, limbs: &mut [[u64; LANES]; 5]) {
    for i in 0..5 {
        limbs[i] = field.0[i].store();
    }
}

/// Decides the few addresses that pass the filter.
#[cold]
#[inline(never)]
fn check(hits: &mut Vec<Hit>, run: Run, mask: u8, tail: &[[u64; LANES]; 3], index: u64) {
    for lane in (0..LANES).filter(|lane| mask >> lane & 1 == 1) {
        let mut hash = [0u8; 20];
        hash[..4].copy_from_slice(&tail[0][lane].to_be_bytes()[4..]);
        hash[4..12].copy_from_slice(&tail[1][lane].to_be_bytes());
        hash[12..].copy_from_slice(&tail[2][lane].to_be_bytes());
        if run.matches_payload(&address::payload(&hash)) {
            hits.push(Hit { lane, index });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigUint;

    /// xorshift64*: reproducible inputs, not randomness.
    struct Numbers(u64);

    impl Numbers {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
    }

    fn lowest_word(value: &BigUint) -> u64 {
        value.to_u64_digits().first().copied().unwrap_or(0)
    }

    #[inline(always)]
    fn filter_one<V: Vector>(filter: &Filter, hash: &BigUint) -> bool {
        let digits = hash.to_u64_digits();
        let word = |i: usize| digits.get(i).copied().unwrap_or(0);
        // As in Keccak output, the bits above the 160 are other digest bytes.
        let tail = [word(2) | 0xdead_beef << 32, word(1), word(0)].map(|w| V::load(&[w; 8]));
        match filter.candidates(tail) {
            0 => false,
            0xff => true,
            mask => panic!("lanes disagree: {mask:08b}"),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512ifma")]
    unsafe fn filter_one_avx512(filter: &Filter, hash: &BigUint) -> bool {
        filter_one::<vector::Avx512>(filter, hash)
    }

    fn passes(filter: &Filter, hash: &BigUint) -> bool {
        let portable = filter_one::<Portable>(filter, hash);
        #[cfg(target_arch = "x86_64")]
        if accelerated() {
            // SAFETY: the processor supports it.
            assert_eq!(unsafe { filter_one_avx512(filter, hash) }, portable);
        }
        portable
    }

    /// Builds account hashes for which some checksum completes the run, at the edges of the
    /// checksum range, and verifies that the filter keeps all of them.
    #[test]
    fn filter_keeps_every_possible_match() {
        let mut numbers = Numbers(1);
        let big = |v: u64| BigUint::from(v);
        for length in Run::MIN..=Run::MAX {
            let run = Run::new(length).unwrap();
            let filter = Filter::new(run);
            let m = big(run.modulus());
            let odd = big(29u64.pow(length));
            let prefix = big(u64::from(address::PREFIX)) << 192;
            for c in 0..58u64 {
                let digit_run = big(c * run.repunit());
                for near in [0, u64::from(u32::MAX), numbers.next() >> 32] {
                    // hash * 2^32 = digit_run - prefix - checksum (mod 58^n) needs the right side
                    // to be a multiple of 2^n, which fixes the low bits of the checksum.
                    let step: u64 = 1 << length;
                    let wanted: BigUint = (&digit_run + (&m << 200) - &prefix) % &m;
                    let low = lowest_word(&(&wanted % step));
                    let checksum = near / step * step + low;
                    assert!(checksum <= u64::from(u32::MAX));
                    let rest: BigUint = (wanted + &m * 5u8 * (1u64 << 32) - checksum) % &m;
                    let shifted: BigUint = rest >> length;
                    let inverse = big(1 << (32 - length));
                    let inverse = inverse.modpow(&(&odd / 29u8 * 28u8 - 1u8), &odd);
                    let smallest: BigUint = shifted * inverse % &odd;
                    // Any multiple of 29^n can be added; fill the 160 bits.
                    let filler = (big(numbers.next()) << 64 | big(numbers.next())) << 31;
                    let hash: BigUint = &smallest + filler / &odd * &odd;
                    assert!(hash.bits() <= 160);

                    let payload = &prefix + (&hash << 32) + checksum;
                    assert_eq!(payload % &m, digit_run, "test construction");
                    assert!(
                        passes(&filter, &hash),
                        "run {length}, digit {c}, {checksum}"
                    );
                }
            }
        }
    }

    #[test]
    fn filter_drops_almost_everything_else() {
        let mut numbers = Numbers(2);
        for (length, most) in [(7, 0.13), (8, 0.004), (9, 0.0004)] {
            let filter = Filter::new(Run::new(length).unwrap());
            let samples = 40_000;
            let kept = (0..samples)
                .filter(|_| {
                    let words = [numbers.next() >> 32, numbers.next(), numbers.next()];
                    let hash = words
                        .iter()
                        .fold(BigUint::ZERO, |h, w| h << 64 | BigUint::from(*w));
                    passes(&filter, &hash)
                })
                .count();
            assert!(
                (kept as f64) < most * f64::from(samples),
                "{length}: {kept}"
            );
        }
    }

    /// Runs of seven and more are too rare to appear in a test, so compare every address that
    /// passes the filter inside the real search loop with the exact condition.
    #[test]
    fn search_passes_on_exactly_the_possible_long_runs() {
        const GROUPS: u64 = 8;
        let public = ProjectivePoint::GENERATOR * Scalar::from(0x5eed_u64);
        for portable in [true, false] {
            let start =
                |run| CpuSearcher::with_base(public, run, 1, [77, 88, 99, 11], portable).unwrap();
            for (length, least) in [(7, 5000), (8, 60), (9, 0)] {
                let run = Run::new(length).unwrap();
                let mut searcher = start(run);
                searcher.run = Run::ANY;
                let mut kept: Vec<_> = searcher
                    .run_batch(GROUPS)
                    .unwrap()
                    .into_iter()
                    .map(|found| found.offset.to_hex())
                    .collect();
                kept.sort();

                let m = u128::from(run.modulus());
                let mut possible = Vec::new();
                for lane in 0..LANES {
                    let mut point = searcher.offset_at(lane, 0).apply(&public);
                    for index in 0..GROUPS * STEP {
                        let mut payload = address::payload(&address::hash20(&point));
                        payload[21..].fill(0);
                        let n = payload
                            .iter()
                            .fold(0, |r, byte| (r << 8 | u128::from(*byte)) % m);
                        let digit_runs = (0..58).map(|c| c * u128::from(run.repunit()));
                        if digit_runs.into_iter().any(|t| (t + m - n) % m < 1 << 32) {
                            possible.push(searcher.offset_at(lane, index).to_hex());
                        }
                        point += ProjectivePoint::GENERATOR;
                    }
                }
                possible.sort();
                assert!(possible.len() >= least, "{length}: {}", possible.len());
                assert_eq!(kept, possible, "run {length}, portable {portable}");
            }
        }
    }

    fn value(limbs: &Limbs) -> BigUint {
        limbs
            .iter()
            .rev()
            .fold(BigUint::ZERO, |v, limb| (v << 52) + *limb)
    }

    /// `[a * b, a^2, a - c, a - c - d, -c - d, a, 1 / a]`, all canonical.
    #[inline(always)]
    fn field_results<V: Vector>([a, b, c, d]: [&Limbs; 4]) -> [Limbs; 7] {
        let [a, b, c, d] = [a, b, c, d].map(|l| Field::<V>(l.map(|limb| V::load(&[limb; 8]))));
        [
            a.mul(b),
            a.square(),
            a.sub(c),
            a.sub2(c, d),
            Field::neg_sum(c, d),
            a,
            a.invert(),
        ]
        .map(|r| r.canonical().0.map(|limb| limb.store()[3]))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512ifma")]
    unsafe fn field_results_avx512(inputs: [&Limbs; 4]) -> [Limbs; 7] {
        field_results::<vector::Avx512>(inputs)
    }

    #[test]
    fn field_matches_big_integers_at_the_limits() {
        let full = (1u64 << 52) - 1;
        let p = (BigUint::from(1u8) << 256) - 0x1_0000_03d1u64;
        let p_low = 0xf_fffe_ffff_fc2f;
        // Products and canonical values: top limb up to 2^48.
        let mut tight: Vec<Limbs> = vec![
            [0; 5],
            [1, 0, 0, 0, 0],
            [p_low - 1, full, full, full, full >> 4],
            [p_low, full, full, full, full >> 4],
            [p_low + 1, full, full, full, full >> 4],
            [full, full, full, full, full >> 4],
            [0, 0, 0, 0, 1 << 48],
            [full >> 8, 0, 0, 0, 1 << 48],
        ];
        // Differences: top limb below 2^51.
        let mut loose = tight.clone();
        loose.push([full, full, full, full, (1 << 51) - 1]);
        loose.push([0, 0, 0, 0, (1 << 51) - 1]);
        let mut numbers = Numbers(3);
        for _ in 0..24 {
            let mut limbs = [(); 5].map(|()| numbers.next() & full);
            limbs[4] &= full >> 4;
            tight.push(limbs);
            limbs[4] |= 5 << 48;
            loose.push(limbs);
        }

        for (i, a) in loose.iter().enumerate() {
            for (j, b) in loose.iter().enumerate() {
                // Over all pairs of a and b, every c meets every a and many d.
                let (c, d) = (&tight[j % tight.len()], &tight[(i + j) % tight.len()]);
                let results = field_results::<Portable>([a, b, c, d]);
                #[cfg(target_arch = "x86_64")]
                if accelerated() {
                    // SAFETY: the processor supports it.
                    assert_eq!(unsafe { field_results_avx512([a, b, c, d]) }, results);
                }
                let [av, bv, cv, dv] = [a, b, c, d].map(value);
                let expected = [
                    &av * &bv % &p,
                    &av * &av % &p,
                    (&av + &p * 4u8 - &cv) % &p,
                    (&av + &p * 4u8 - &cv - &dv) % &p,
                    (&p * 4u8 - &cv - &dv) % &p,
                    &av % &p,
                ];
                assert_eq!(results[..6].iter().map(value).collect::<Vec<_>>(), expected);
                if &av % &p != BigUint::ZERO {
                    assert_eq!(value(&results[6]) * av % &p, BigUint::from(1u8));
                }
            }
        }
    }
}
