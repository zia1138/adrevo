#[allow(dead_code)]
mod packed_seq;
mod seeding;

use std::io::{self, BufRead, BufWriter, Write};
use std::process::ExitCode;

use packed_seq::{PackedSeq, PackedSeqSlice};
use seeding::{InvalidSeedingParameter, hash::xxh64};
use seeding::syncmers::{SeqAccess, Syncmer, SyncmerIterator, SyncmerParameters};

/// Run the candidate through the same generic input interface used by Strobealign.
/// Validate each selected seed against the original bases at its reported position.
fn select<S: SeqAccess>(
    input: S,
    bases: &[u8],
    parameters: &SyncmerParameters,
) -> Result<Vec<Syncmer>, String> {
    let k = parameters.k;
    let mut previous = None;
    let mut seeds = Vec::new();
    let iterator: SyncmerIterator<S> = SyncmerIterator::new(input, k, parameters.s, parameters.t);
    for seed in iterator {
        let start = seed.position;
        if previous.is_some_and(|last| start <= last) {
            return Err(format!("seed position {start} is duplicated or out of order"));
        }
        let window = start
            .checked_add(k)
            .and_then(|end| bases.get(start..end))
            .ok_or_else(|| format!("seed position {start} is out of bounds"))?;
        let (hash, forward) = canonical_seed(window)
            .ok_or_else(|| format!("seed position {start} spans an ambiguous base"))?;
        if seed.hash() != hash || seed.is_forward() != forward {
            return Err(format!("incorrect canonical hash or orientation at position {start}"));
        }
        seeds.push(seed);
        previous = Some(start);
    }
    Ok(seeds)
}

/// Compute the upstream hash and orientation independently of the candidate.
fn canonical_seed(window: &[u8]) -> Option<(u64, bool)> {
    let mut forward = 0;
    let mut reverse = 0;
    for (offset, base) in window.iter().enumerate() {
        let bits = match base {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            b'T' => 3,
            _ => return None,
        };
        forward = (forward << 2) | bits;
        reverse |= (3 - bits) << (2 * offset);
    }
    Some((xxh64(forward.min(reverse)), forward <= reverse))
}

fn require(condition: bool, message: &str) -> Result<(), String> {
    if condition {
        Ok(())
    } else {
        Err(message.to_owned())
    }
}

/// Check the public types, supported inputs, and strand behavior before scoring.
fn compatibility_probes(parameters: &SyncmerParameters) -> Result<(), String> {
    fn require_traits<T: std::fmt::Debug + Clone + Eq>() {}
    fn require_copy<T: Copy>() {}
    require_traits::<Syncmer>();
    require_traits::<SyncmerParameters>();
    require_copy::<Syncmer>();
    let try_new: fn(usize, usize) -> Result<SyncmerParameters, InvalidSeedingParameter> =
        SyncmerParameters::try_new;
    for (k, s) in [(18, 14), (20, 16), (22, 18), (23, 17), (16, 12), (24, 18)] {
        let used = try_new(k, s).map_err(|error| error.to_string())?;
        require(
            (used.k, used.s, used.t) == (k, s, (k - s) / 2 + 1),
            "SyncmerParameters changed the accepted parameters",
        )?;
    }
    require(
        try_new(7, 5).is_err() && try_new(20, 22).is_err() && try_new(20, 17).is_err(),
        "SyncmerParameters accepted invalid parameters",
    )?;
    let short = b"ACGT".as_slice();
    require(
        SeqAccess::len(&short) == 4
            && (0_u8..4).all(|base| SeqAccess::nucleotide_bits(&short, base as usize) == base),
        "SeqAccess changed the ASCII sequence encoding",
    )?;
    require(select(short, short, parameters)?.is_empty(), "short input yielded seeds")?;
    let ambiguous = b"ACGTACCCGGTGCACGTATAGCGTTNNGGAACCCGTAGACTATAGCACGTT".as_slice();
    select(ambiguous, ambiguous, parameters)?;

    let packed_bases = b"CCACGTACCCGGTGCACGTATAGCGTTGGAACCCGTAGACTATAGCACGTTA".as_slice();
    let packed = PackedSeq::from_slice(packed_bases);
    require(
        select(&packed, packed_bases, parameters)? == select(packed_bases, packed_bases, parameters)?,
        "packed and ASCII selections differ",
    )?;
    let bases = &packed_bases[2..packed_bases.len() - 1];
    let slice = PackedSeqSlice::new(&packed, 2, bases.len());
    let ascii = select(bases, bases, parameters)?;
    require(select(&slice, bases, parameters)? == ascii, "packed slice positions differ")?;

    let reverse: Vec<u8> = bases
        .iter()
        .rev()
        .map(|base| match base {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            _ => b'A',
        })
        .collect();
    // Strobealign reuses forward selections at mirrored coordinates for reverse queries.
    let mirrored = select(reverse.as_slice(), &reverse, parameters)?;
    require(
        ascii.len() == mirrored.len()
            && ascii.iter().zip(mirrored.iter().rev()).all(|(a, b)| {
                b.position == bases.len() - parameters.k - a.position && a.hash() == b.hash()
            }),
        "reverse complement did not mirror the selected positions and hashes",
    )?;
    for mut seed in ascii {
        let (hash, forward, position) = (seed.hash(), seed.is_forward(), seed.position);
        let () = seed.toggle_orientation();
        require(
            (seed.hash(), seed.is_forward(), seed.position) == (hash, !forward, position),
            "toggle_orientation must only flip the strand",
        )?;
    }
    Ok(())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let parameters = SyncmerParameters::try_new(20, 16)?;
    compatibility_probes(&parameters).map_err(|error| format!("compatibility probe: {error}"))?;

    // Read one sequence per TSV row and return its original ID and selected offsets.
    let mut output = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut fields = line.split('\t');
        let (Some(id), Some(representation), Some(sequence), None) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return Err("batch line must contain an ID, a representation and a sequence".into());
        };
        let bases = sequence.as_bytes();
        let result = match representation {
            "ascii" => select(bases, bases, &parameters),
            "packed" => {
                let packed = PackedSeq::from_slice(bases);
                let slice = PackedSeqSlice::new(&packed, 0, bases.len());
                select(&slice, bases, &parameters)
            }
            _ => return Err(format!("unknown representation for {id}: {representation}").into()),
        };
        let seeds = result.map_err(|error| format!("{id}: {error}"))?;
        write!(output, "{id}\t")?;
        for (index, seed) in seeds.iter().enumerate() {
            if index > 0 {
                write!(output, ",")?;
            }
            write!(output, "{}", seed.position)?;
        }
        writeln!(output)?;
    }
    output.flush()?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
