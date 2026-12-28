use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};

use age::secrecy::{ExposeSecret, SecretString};
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use tron_vanity::key::{Offset, SecretKey, public_key_to_hex};
use tron_vanity::{address, seedfile};
use zeroize::Zeroize;

const MIN_PASSPHRASE: usize = 12;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Key machine: create an encrypted seed key and print its public key
    Keygen {
        /// New age file for the seed key
        #[arg(long, default_value = "seed.age")]
        seed: PathBuf,
    },
    /// Search machine: find an offset from a public key only
    #[cfg(any(feature = "cpu", feature = "gpu"))]
    Search(SearchArgs),
    /// Key machine: add the offset to the seed key and show the final private key once
    Combine {
        #[arg(long, default_value = "seed.age")]
        seed: PathBuf,
        /// Offset printed by `search`
        #[arg(long)]
        offset: String,
        /// Address printed by `search`; the result must reproduce it
        #[arg(long)]
        address: String,
    },
    /// List OpenCL devices
    #[cfg(feature = "gpu")]
    Devices,
}

#[cfg(any(feature = "cpu", feature = "gpu"))]
#[derive(clap::Args)]
struct SearchArgs {
    /// Public key printed by `keygen`
    #[arg(long)]
    public_key: String,
    /// How many identical characters the address must end with (2 to 9)
    #[arg(long, default_value_t = 8)]
    run: u32,
    /// Search on the CPU instead of an OpenCL device
    #[cfg(all(feature = "cpu", feature = "gpu"))]
    #[arg(long, conflicts_with_all = ["device", "inverse_multiple"])]
    cpu: bool,
    /// CPU threads; all of them by default
    #[cfg(feature = "cpu")]
    #[arg(long)]
    threads: Option<usize>,
    /// Device number from `devices`
    #[cfg(feature = "gpu")]
    #[arg(long, default_value_t = 0)]
    device: usize,
    /// Parallel points divided by 255; lower it if the device runs out of memory
    #[cfg(feature = "gpu")]
    #[arg(long, default_value_t = 16384)]
    inverse_multiple: usize,
    /// Stop without a result after this many seconds, for example to measure speed
    #[arg(long)]
    max_seconds: Option<u64>,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Keygen { seed } => keygen(&seed),
        Command::Combine {
            seed,
            offset,
            address,
        } => combine(&seed, &offset, &address),
        #[cfg(any(feature = "cpu", feature = "gpu"))]
        Command::Search(args) => search(&args),
        #[cfg(feature = "gpu")]
        Command::Devices => {
            for (i, name) in tron_vanity::search::device_names()?.iter().enumerate() {
                println!("{i}: {name}");
            }
            Ok(())
        }
    }
}

fn keygen(path: &Path) -> Result<()> {
    ensure!(!path.exists(), "{} already exists", path.display());
    let passphrase = prompt("New passphrase (cannot be recovered): ")?;
    ensure!(
        passphrase.expose_secret().chars().count() >= MIN_PASSPHRASE,
        "use at least {MIN_PASSPHRASE} characters"
    );
    let repeated = prompt("Repeat passphrase: ")?;
    ensure!(
        passphrase.expose_secret() == repeated.expose_secret(),
        "passphrases differ"
    );

    let key = SecretKey::generate()?;
    seedfile::write_new(path, &seedfile::encrypt(&key, passphrase)?)?;
    // Read the file back so that a public key is only published for a seed that can be opened.
    let public = public_key_to_hex(&open_seed(path, repeated)?.public_point());
    ensure!(
        public == public_key_to_hex(&key.public_point()),
        "the seed file does not match the generated key"
    );
    eprintln!("Seed key encrypted in {}. Back it up.", path.display());
    println!("{public}");
    Ok(())
}

fn combine(path: &Path, offset: &str, expected: &str) -> Result<()> {
    let mut stdout = io::stdout();
    ensure!(
        stdout.is_terminal() && io::stdin().is_terminal(),
        "combine shows a private key and only runs in a terminal, never into a file or pipe"
    );
    let offset = Offset::from_hex(offset)?;
    let key = open_seed(path, prompt("Seed passphrase: ")?)?.add_offset(&offset)?;
    let actual = address::encode(&address::hash20(&key.public_point()));
    ensure!(
        actual == expected.trim(),
        "this seed and offset give {actual}, not {expected}; the private key was not shown"
    );

    // The alternate screen keeps the key out of the terminal's scrollback.
    write!(
        stdout,
        "\x1b[?1049h\x1b[H\x1b[2JAddress:     {actual}\r\nPrivate key: {}\r\n\r\nImport it into your wallet, then press Enter to clear the screen.",
        *key.to_hex()
    )?;
    stdout.flush()?;
    let waited = io::stdin().read_line(&mut String::new());
    write!(stdout, "\x1b[2J\x1b[?1049l")?;
    stdout.flush()?;
    waited?;
    println!("Done: {actual}");
    Ok(())
}

fn open_seed(path: &Path, passphrase: SecretString) -> Result<SecretKey> {
    let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    seedfile::decrypt(&data, passphrase)
}

fn prompt(text: &str) -> Result<SecretString> {
    let mut line = rpassword::prompt_password(text).context("reading the passphrase")?;
    let secret = SecretString::from(line.as_str());
    line.zeroize();
    Ok(secret)
}

#[cfg(feature = "cpu")]
fn cpu_engine(
    args: &SearchArgs,
    public: k256::ProjectivePoint,
    run: tron_vanity::run::Run,
) -> Result<Box<dyn tron_vanity::found::Engine>> {
    let threads = match args.threads {
        Some(threads) => threads,
        None => std::thread::available_parallelism()?.get(),
    };
    let searcher = tron_vanity::cpu::CpuSearcher::new(public, run, threads)?;
    if !searcher.is_accelerated() {
        eprintln!("This CPU lacks AVX-512 IFMA; the slow portable search is used.");
    }
    Ok(Box::new(searcher))
}

#[cfg(feature = "gpu")]
fn opencl_engine(
    args: &SearchArgs,
    public: k256::ProjectivePoint,
    run: tron_vanity::run::Run,
) -> Result<Box<dyn tron_vanity::found::Engine>> {
    let multiple = args.inverse_multiple;
    let searcher = tron_vanity::search::Searcher::new(args.device, public, run, multiple)?;
    Ok(Box::new(searcher))
}

#[cfg(any(feature = "cpu", feature = "gpu"))]
fn search(args: &SearchArgs) -> Result<()> {
    use std::time::{Duration, Instant};
    use tron_vanity::key::public_key_from_hex;
    use tron_vanity::run::Run;

    let run = Run::new(args.run)?;
    let public = public_key_from_hex(&args.public_key)?;
    #[cfg(all(feature = "cpu", feature = "gpu"))]
    let engine = if args.cpu { cpu_engine } else { opencl_engine };
    #[cfg(all(feature = "cpu", not(feature = "gpu")))]
    let engine = cpu_engine;
    #[cfg(all(feature = "gpu", not(feature = "cpu")))]
    let engine = opencl_engine;
    let mut searcher = engine(args, public, run)?;
    let limit = args.max_seconds.map(Duration::from_secs);
    let started = Instant::now();
    let mut reported = started;
    loop {
        let found = searcher.step()?;
        let elapsed = started.elapsed();
        let attempts = searcher.attempts() as f64;
        let status = || {
            // Probability of having succeeded by now; it never counts down.
            let chance = 1.0 - (-attempts / run.expected_attempts() as f64).exp();
            format!(
                "{:.1} MH/s, {:.0} s, {:.1}% chance so far",
                attempts / elapsed.as_secs_f64() / 1e6,
                elapsed.as_secs_f64(),
                chance * 100.0
            )
        };
        if let Some(hit) = found.first() {
            eprintln!("{}", status());
            println!("address: {}\noffset:  {}", hit.address, hit.offset.to_hex());
            return Ok(());
        }
        if limit.is_some_and(|l| elapsed >= l) {
            anyhow::bail!("time limit reached without a match: {}", status());
        }
        if reported.elapsed() >= Duration::from_secs(10) {
            reported = Instant::now();
            eprintln!("{}", status());
        }
    }
}
