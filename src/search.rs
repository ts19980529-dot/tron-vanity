//! OpenCL search. Everything in this module works on public data only.

use std::ptr;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail, ensure};
use k256::elliptic_curve::sec1::ToSec1Point;
use k256::{AffinePoint, FieldBytes, ProjectivePoint};
use opencl3::command_queue::CommandQueue;
use opencl3::context::Context;
use opencl3::device::{CL_DEVICE_TYPE_ALL, Device, get_all_devices};
use opencl3::kernel::{ExecuteKernel, Kernel};
use opencl3::memory::{Buffer, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
use opencl3::program::Program;
use opencl3::types::{CL_BLOCKING, cl_uint, cl_ulong};

use crate::address;
use crate::key::Offset;
use crate::run::Run;

const KECCAK: &str = include_str!("../kernels/vendor/profanity2/keccak.cl");
const PROFANITY: &str = include_str!("../kernels/vendor/profanity2/profanity.cl");
const TRON: &str = include_str!("../kernels/tron.cl");

/// Points that share one modular inversion, as in profanity2.
const INVERSE_SIZE: usize = 255;
const LOCAL_SIZE: usize = 64;
/// Only sizes the result buffer that `profanity_init` clears; scoring is not used.
const MAX_SCORE: usize = 1;
const MAX_HITS: usize = 4095;
const MAX_BATCH: u32 = 64;
const BATCH_TARGET: Duration = Duration::from_millis(250);

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct MpNumber([cl_uint; 8]);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Point {
    x: MpNumber,
    y: MpNumber,
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
struct Ulong4([cl_ulong; 4]);

/// Mirrors `result` in profanity.cl.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ScoreResult {
    found: cl_uint,
    found_id: cl_uint,
    hash: [u8; 20],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub address: String,
    pub offset: Offset,
}

pub fn device_names() -> Result<Vec<String>> {
    devices()?
        .into_iter()
        .map(|d| Device::new(d).name().map_err(cl("device name")))
        .collect()
}

pub struct Searcher {
    queue: CommandQueue,
    inverse: Kernel,
    iterate: Kernel,
    delta_x: Buffer<MpNumber>,
    inverses: Buffer<MpNumber>,
    prev_lambda: Buffer<MpNumber>,
    hits: Buffer<[cl_uint; 2]>,
    seed_public: ProjectivePoint,
    run: Run,
    base: [u64; 4],
    points: usize,
    rounds_done: u64,
    batch: u32,
    // Dropped last: the kernels and buffers above belong to it.
    _context: Context,
}

impl Searcher {
    /// `inverse_multiple * 255` points are advanced in parallel. 16384 suits a discrete GPU.
    pub fn new(
        device_index: usize,
        seed_public: ProjectivePoint,
        run: Run,
        inverse_multiple: usize,
    ) -> Result<Self> {
        let mut random = [0u8; 32];
        getrandom::fill(&mut random).map_err(|e| anyhow!("system random source: {e}"))?;
        let mut base = [0u64; 4];
        for (word, bytes) in base.iter_mut().zip(random.as_chunks().0) {
            *word = u64::from_le_bytes(*bytes);
        }
        // Work item ids are added to the top word, which must not wrap.
        base[3] >>= 16;
        Self::with_base(device_index, seed_public, run, inverse_multiple, base)
    }

    /// `base` is the first offset to try, least significant word first.
    pub fn with_base(
        device_index: usize,
        seed_public: ProjectivePoint,
        run: Run,
        inverse_multiple: usize,
        base: [u64; 4],
    ) -> Result<Self> {
        ensure!(inverse_multiple > 0, "inverse multiple must be positive");
        ensure!(base[3] < 1 << 48, "base offset is too large");
        let points = INVERSE_SIZE * inverse_multiple;
        ensure!(points <= u32::MAX as usize, "too many points");

        let id = *devices()?
            .get(device_index)
            .ok_or_else(|| anyhow!("no OpenCL device number {device_index}"))?;
        let device = Device::new(id);
        let context = Context::from_device(&device).map_err(cl("context"))?;
        let queue =
            CommandQueue::create_default_with_properties(&context, 0, 0).map_err(cl("queue"))?;
        let source = [KECCAK, PROFANITY, TRON].join("\n");
        let program = Program::create_and_build_from_source(&context, &source, &options(run))
            .map_err(|log| anyhow!("kernel build failed:\n{log}"))?;
        let kernel = |name| Kernel::create(&program, name).map_err(cl(name));
        let (init, inverse, iterate) = (
            kernel("profanity_init")?,
            kernel("profanity_inverse")?,
            kernel("tron_iterate")?,
        );

        let table = precompute();
        // SAFETY: no host pointers are attached; every buffer is written before it is read.
        let (mut precomp, delta_x, inverses, prev_lambda, scores, hits) = unsafe {
            (
                buffer::<Point>(&context, CL_MEM_READ_ONLY, table.len())?,
                buffer(&context, CL_MEM_READ_WRITE, points)?,
                buffer(&context, CL_MEM_READ_WRITE, points)?,
                buffer(&context, CL_MEM_READ_WRITE, points)?,
                buffer::<ScoreResult>(&context, CL_MEM_READ_WRITE, MAX_SCORE + 1)?,
                buffer(&context, CL_MEM_READ_WRITE, MAX_HITS + 1)?,
            )
        };

        let start = to_point(&seed_public);
        // SAFETY: argument types and buffer lengths match the declaration of profanity_init, and
        // `table` outlives the blocking write.
        unsafe {
            queue
                .enqueue_write_buffer(&mut precomp, CL_BLOCKING, 0, &table, &[])
                .map_err(cl("write table"))?;
            // Small slices keep each launch short enough for display watchdogs.
            let slice = points.div_ceil(20);
            let mut done = 0;
            while done < points {
                let size = slice.min(points - done);
                ExecuteKernel::new(&init)
                    .set_arg(&precomp)
                    .set_arg(&delta_x)
                    .set_arg(&prev_lambda)
                    .set_arg(&scores)
                    .set_arg(&Ulong4(base))
                    .set_arg(&to_ulong4(&start.x))
                    .set_arg(&to_ulong4(&start.y))
                    .set_global_work_offset(done)
                    .set_global_work_size(size)
                    .enqueue_nd_range(&queue)
                    .map_err(cl("profanity_init"))?;
                done += size;
            }
        }
        queue.finish().map_err(cl("profanity_init"))?;

        Ok(Self {
            queue,
            inverse,
            iterate,
            delta_x,
            inverses,
            prev_lambda,
            hits,
            seed_public,
            run,
            base,
            points,
            rounds_done: 0,
            batch: 1,
            _context: context,
        })
    }

    pub fn points_per_round(&self) -> u64 {
        self.points as u64
    }

    pub fn attempts(&self) -> u64 {
        self.rounds_done * self.points_per_round()
    }

    /// The offset that work item `id` tests in `round`, counted from zero.
    ///
    /// Initialization leaves the point at `base + 1`, and each round adds one before hashing.
    pub fn offset_at(&self, id: u32, round: u64) -> Offset {
        let mut words = self.base;
        words[3] += u64::from(id);
        let mut carry = round + 2;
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

    /// Runs a batch of about a quarter second and returns its matches.
    pub fn step(&mut self) -> Result<Vec<Found>> {
        let started = Instant::now();
        let found = self.run_batch(self.batch)?;
        if started.elapsed() < BATCH_TARGET && self.batch < MAX_BATCH {
            self.batch *= 2;
        }
        Ok(found)
    }

    /// Runs `rounds` rounds. Every match is recomputed with an independent curve implementation.
    pub fn run_batch(&mut self, rounds: u32) -> Result<Vec<Found>> {
        let mut hits = vec![[0; 2]; MAX_HITS + 1];
        let inverse_items = self.points / INVERSE_SIZE;
        // SAFETY: argument types and buffer lengths match the kernels. The queue is in order, so
        // each kernel sees the results of the one before, and both transfers block.
        unsafe {
            self.queue
                .enqueue_write_buffer(&mut self.hits, CL_BLOCKING, 0, &hits[..1], &[])
                .map_err(cl("clear hits"))?;
            for round in 0..rounds {
                self.launch(
                    ExecuteKernel::new(&self.inverse)
                        .set_arg(&self.delta_x)
                        .set_arg(&self.inverses),
                    inverse_items,
                )?;
                self.launch(
                    ExecuteKernel::new(&self.iterate)
                        .set_arg(&self.delta_x)
                        .set_arg(&self.inverses)
                        .set_arg(&self.prev_lambda)
                        .set_arg(&self.hits)
                        .set_arg(&round),
                    self.points,
                )?;
            }
            self.queue
                .enqueue_read_buffer(&self.hits, CL_BLOCKING, 0, &mut hits, &[])
                .map_err(cl("read hits"))?;
        }

        let count = hits[0][0] as usize;
        if count > MAX_HITS {
            bail!("{count} matches in one batch do not fit the buffer; use a longer run");
        }
        let found = hits[1..=count]
            .iter()
            .map(|[id, round]| self.verify(*id, self.rounds_done + u64::from(*round)))
            .collect();
        self.rounds_done += u64::from(rounds);
        found
    }

    unsafe fn launch(&self, kernel: &mut ExecuteKernel, size: usize) -> Result<()> {
        kernel.set_global_work_size(size);
        if size.is_multiple_of(LOCAL_SIZE) {
            kernel.set_local_work_size(LOCAL_SIZE);
        }
        // SAFETY: the caller has set every argument.
        unsafe { kernel.enqueue_nd_range(&self.queue) }.map_err(cl("kernel launch"))?;
        Ok(())
    }

    fn verify(&self, id: u32, round: u64) -> Result<Found> {
        let offset = self.offset_at(id, round);
        let address = address::encode(&address::hash20(&offset.apply(&self.seed_public)));
        ensure!(
            self.run.matches(&address),
            "the device reported a match that does not verify; do not trust this device or driver"
        );
        Ok(Found { address, offset })
    }
}

fn devices() -> Result<Vec<opencl3::types::cl_device_id>> {
    get_all_devices(CL_DEVICE_TYPE_ALL).map_err(cl("no OpenCL device found"))
}

fn cl<E: std::fmt::Display>(what: &str) -> impl Fn(E) -> anyhow::Error + '_ {
    move |e| anyhow!("OpenCL: {what}: {e}")
}

unsafe fn buffer<T>(context: &Context, flags: u64, length: usize) -> Result<Buffer<T>> {
    // SAFETY: a null host pointer is valid for these flags.
    unsafe { Buffer::create(context, flags, length, ptr::null_mut()) }.map_err(cl("buffer"))
}

fn options(run: Run) -> String {
    let pre = Run::new(run.length().min(4)).expect("2 to 4");
    format!(
        "-D PROFANITY_INVERSE_SIZE={INVERSE_SIZE} -D PROFANITY_MAX_SCORE={MAX_SCORE} \
         -D TRON_MODULUS={}UL -D TRON_REPUNIT={}UL -D TRON_PRE_MODULUS={}UL \
         -D TRON_PRE_REPUNIT={}UL -D TRON_MAX_HITS={MAX_HITS}",
        run.modulus(),
        run.repunit(),
        pre.modulus(),
        pre.repunit()
    )
}

/// `table[(word * 8 + byte) * 255 + value - 1] = value * 2^(64 word + 8 byte) * G`.
fn precompute() -> Vec<Point> {
    let mut table = Vec::with_capacity(4 * 8 * 255);
    let mut step = ProjectivePoint::GENERATOR;
    for _ in 0..32 {
        let mut current = step;
        for _ in 0..255 {
            table.push(to_point(&current));
            current += step;
        }
        step = current;
    }
    table
}

fn to_point(point: &ProjectivePoint) -> Point {
    let encoded = AffinePoint::from(*point).to_sec1_point(false);
    let number = |bytes: &FieldBytes| {
        let mut words = [0; 8];
        for (word, chunk) in words.iter_mut().rev().zip(bytes.as_chunks().0) {
            *word = u32::from_be_bytes(*chunk);
        }
        MpNumber(words)
    };
    Point {
        x: number(encoded.x().expect("not the identity")),
        y: number(encoded.y().expect("uncompressed")),
    }
}

fn to_ulong4(number: &MpNumber) -> Ulong4 {
    let mut words = [0; 4];
    for (word, pair) in words.iter_mut().zip(number.0.as_chunks().0) {
        let [low, high] = *pair;
        *word = u64::from(low) | u64::from(high) << 32;
    }
    Ulong4(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Big-endian words of a 25-byte number, laid out like `tron_payload` does.
    fn words(value: [u8; 25]) -> [cl_uint; 7] {
        let mut out = [u32::from(value[0]); 7];
        for (word, chunk) in out[1..].iter_mut().zip(value[1..].as_chunks().0) {
            *word = u32::from_be_bytes(*chunk);
        }
        out
    }

    /// `high * 58^12 + tail`, where `tail` holds the last twelve Base58 digits.
    fn number(high: u128, digits: [u8; 12]) -> [u8; 25] {
        let mut out = [0u8; 25];
        out[9..].copy_from_slice(&high.to_be_bytes());
        for digit in digits {
            let mut carry = u32::from(digit);
            for byte in out.iter_mut().rev() {
                carry += u32::from(*byte) * 58;
                *byte = carry as u8;
                carry >>= 8;
            }
            assert_eq!(carry, 0);
        }
        out
    }

    /// Long runs are too rare to find in a test, so feed crafted numbers to the match function.
    #[test]
    fn match_function_covers_every_run_length() {
        let device = Device::new(devices().unwrap()[0]);
        let context = Context::from_device(&device).unwrap();
        let queue = CommandQueue::create_default_with_properties(&context, 0, 0).unwrap();
        let harness =
            "__kernel void harness(__global const uint * const in, __global uint * const out) {
            uint n[7];
            for (int i = 0; i < 7; ++i) n[i] = in[get_global_id(0) * 7 + i];
            out[get_global_id(0)] = tron_match(n);
        }";

        for length in Run::MIN..=Run::MAX {
            let run = Run::new(length).unwrap();
            let n = length as usize;
            let (mut input, mut expected) = (Vec::new(), Vec::new());
            for high in [1u128, 0x1234_5678_9abc_def0, u128::MAX >> 1] {
                for c in 0..58u8 {
                    let other = (c + 1) % 58;
                    let mut digits = [other; 12];
                    digits[12 - n..].fill(c);
                    input.extend(words(number(high, digits)));
                    expected.push(1);
                    // One wrong digit anywhere inside the run must be rejected.
                    for wrong in 12 - n..12 {
                        let mut near = digits;
                        near[wrong] = (c + 29) % 58;
                        input.extend(words(number(high, near)));
                        expected.push(0);
                    }
                }
            }

            let source = [KECCAK, PROFANITY, TRON, harness].join("\n");
            let program =
                Program::create_and_build_from_source(&context, &source, &options(run)).unwrap();
            let kernel = Kernel::create(&program, "harness").unwrap();
            let mut output = vec![9u32; expected.len()];
            // SAFETY: buffer lengths and argument types match the harness; both transfers block.
            unsafe {
                let mut data = buffer::<cl_uint>(&context, CL_MEM_READ_ONLY, input.len()).unwrap();
                let result = buffer::<cl_uint>(&context, CL_MEM_READ_WRITE, output.len()).unwrap();
                queue
                    .enqueue_write_buffer(&mut data, CL_BLOCKING, 0, &input, &[])
                    .unwrap();
                ExecuteKernel::new(&kernel)
                    .set_arg(&data)
                    .set_arg(&result)
                    .set_global_work_size(output.len())
                    .enqueue_nd_range(&queue)
                    .unwrap();
                queue
                    .enqueue_read_buffer(&result, CL_BLOCKING, 0, &mut output, &[])
                    .unwrap();
            }
            assert_eq!(output, expected, "run length {length}");
        }
    }
}
