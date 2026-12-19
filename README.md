# priwo

I/O for common pulsar and FRB data formats, in Rust.

priwo reads and writes the files that pulsar software produces. Each format is
a plain, owned Rust type with the same four entry points:

```rust
let x = Format::read(path)?;      // or Format::from_bytes(&bytes)?
let bytes = x.to_bytes()?;        // validates everything first
x.write(path)?;                   // writes nothing if validation fails
```

The goal is a **faithful round-trip**: reading a file and writing it back gives
a byte-identical file. That holds for every test file, including big-endian
data, the uninitialised padding in `.pfd` files, CRLF line endings, and the
exact digits of every value in text formats.

| Module | Format | Type |
| --- | --- | --- |
| `sigproc` | SIGPROC filterbank (`.fil`) | `Filterbank` |
| | SIGPROC time series (`.tim`) | `TimeSeries` |
| | SIGPROC header only | `SigprocHeader` |
| `presto` | info files (`.inf`) | `Inf` |
| | time series (`.dat` + `.inf`) | `Dat` |
| | spectra (`.fft` + `.inf`) | `Fft` |
| | folded data (`.pfd`) | `Pfd` |
| | best profiles (`.bestprof`) | `Bestprof` |
| `timing` | TEMPO/TEMPO2/PINT parameters (`.par`) | `ParFile` |
| | TOAs: Princeton, Parkes, ITOA, TEMPO2 (`.tim`) | `TimFile` |
| | polycos (`polyco.dat`) | `Polycos` |
| | TEMPO residuals (`resid2.tmp`) | `Residuals` |
| `psrfits` | PSRFITS search and fold mode | `PsrFits` |
| `fits` | minimal FITS: headers, HDUs, binary tables | `FitsFile` |

## Examples

```rust
use priwo::sigproc::Filterbank;
use priwo::DynArray2;

let fil = Filterbank::read("obs.fil")?;
println!("{} channels × {} samples", fil.nchans(), fil.nsamples());
if let DynArray2::U8(data) = &fil.data {
    // data has shape (nchans, nsamples) and the on-disk type.
}
```

```rust
use priwo::timing::{ParFile, TimFile};

let mut par = ParFile::read("J1713+0747.par")?;
let tzrmjd = par.mjd("TZRMJD").unwrap(); // full precision, not an f64
par.set("DM", "15.9917");                // only this line is reformatted
par.write("new.par")?;

let tim = TimFile::read("J1713+0747.tim")?;
for toa in tim.toas() {
    println!("{} {} {:?}", toa.mjd, toa.error, toa.flag("fe"));
}
```

## Design

- **Native types.** Arrays keep the element type they had on disk
  (`DynArray1`/`DynArray2` over `u8`, `i8`, `u16`, `i16`, `f32`, `f64`);
  1-, 2- and 4-bit samples are unpacked to `u8`.
- **Precision.** MJDs are `Mjd { day, frac }`. Text formats keep each value's
  text and parse it on demand, so nothing passes through an `f64` unless you
  ask for one.
- **Text formats** (`.par`, `.tim`, polycos, `.bestprof`) keep every line,
  including comments, commands and unknown parameters. A line is reformatted
  only if its contents changed.
- **No partial files.** Writers build and check the whole output in memory
  before opening the file.
- **Pure Rust.** No C libraries; FITS is handled by a small built-in layer.

## References

SIGPROC (<https://github.com/SixByNine/sigproc>), PRESTO
(<https://github.com/scottransom/presto>), TEMPO
(<https://github.com/nanograv/tempo>, <https://tempo.sourceforge.net>),
TEMPO2 (<https://bitbucket.org/psrsoft/tempo2>), PINT
(<https://github.com/nanograv/pint>), and the PSRFITS definition.
There is also a Python version of priwo: <https://github.com/astrogewgaw/priwo>.

## Development

```bash
cargo test   # needs the Python priwo test files; see below
cargo clippy --all-targets -- -D warnings
```

The integration tests read their files from the Python priwo repository's
`tests/data`. By default they look for a checkout next to this one
(`../../py/priwo/tests/data`); set `PRIWO_TEST_DATA` to use another location.
Files the Python priwo lacks, such as real search- and fold-mode PSRFITS files,
are
in this repository's `tests/data` (see its README for their sources).
Set `PRIWO_FITS_SAMPLE` to any FITS file to also check a byte-exact FITS
round-trip of it.

## License

MIT.
