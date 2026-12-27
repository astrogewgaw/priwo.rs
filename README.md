<div style="font-family:JetBrainsMono Nerd Font">
<div align="center">
<img
    alt="priwo: I/O for common pulsar data formats."
    src=https://raw.githubusercontent.com/astrogewgaw/logos/main/priwo/priwo.png
/>
</div>
<br/>

![License][license-badge]
[![Tests][tests-badge]][actions]
![Stars][stars-badge]
[![Issues][issues-badge]][issues]
[![Gitmoji][gitmoji-badge]][gitmoji]

<div align="justify">

<h2>What is this?</h2>

[**`priwo`**][priwo] is a Rust library that allows you to read in and write out
pulsar data from the following data formats:

- [**`SIGPROC`**][sigproc] headers,
- [**`SIGPROC`**][sigproc] filterbank (`*.fil`) files,
- [**`SIGPROC`**][sigproc] time series (`*.tim`) files,
- [**`PRESTO`**][presto] infodata (`*.inf`) files,
- [**`PRESTO`**][presto] time series (`*.dat`) files,
- [**`PRESTO`**][presto] FFT (`*.fft`) files,
- [**`PRESTO`**][presto] folded data (`*.pfd`) files,
- [**`PRESTO`**][presto] best pulse profile (`*.bestprof`) files,
- [**`TEMPO`**][tempo]/[**`TEMPO2`**][tempo2] parameter (`*.par`) files,
- [**`TEMPO`**][tempo]/[**`TEMPO2`**][tempo2] times of arrival (`*.tim`), in
  the Princeton, Parkes, ITOA and TEMPO2 formats,
- [**`TEMPO`**][tempo] polynomial ephemerides (`*.polycos`) files,
- [**`TEMPO`**][tempo] timing residuals (`resid2.tmp`) files,
- [**`PSRFITS`**][psrfits] search-mode and fold-mode files.

It can also read raw data and headers from the [**GMRT**][gmrt], write GMRT ASCII
headers, and read and write beam headers from [**`SPOTLIGHT`**][spotlight].

`priwo`'s API is deliberately _low-level_: each format is a single, plain Rust
type, with the same four functions to read it from a path or from bytes, and to
write it back out. There are no processing or analysis routines. This allows
users to design arbitrary high-level APIs on top of `priwo`'s functionality.
This is unlike most other contemporary libraries, such as [**`your`**][your],
which provide a high-level API for reading in pulsar data along with modules to
process and analyze it. `priwo` has just three dependencies: [**`ndarray`**][ndarray],
[**`num-complex`**][num-complex] and [**`thiserror`**][thiserror]. It is written
in pure Rust, with no C libraries to install (not even `cfitsio`: `priwo` has
its own small FITS reader and writer). This makes it an ideal choice to drop
into your projects, without worrying about [**dependency hell**][dependency_hell].

`priwo` aims for _faithful round-trips_: reading a file and writing it back out
gives a byte-identical file. That includes big-endian data, the uninitialised
padding in `*.pfd` files, the exact digits of every value in text formats (MJDs
are split into a day and a fraction, so they keep sub-nanosecond precision),
comments, unknown parameters, and even Windows line endings. Data arrays keep the type they have
on disk, and writers check everything before they touch a file, so a failed
write never leaves a half-written file behind.

`priwo` is well-tested, against files written by SIGPROC, PRESTO, TEMPO and
PSRCHIVE, and by the Parkes and Arecibo telescopes. Its PSRFITS support is
checked against [**`cfitsio`**][cfitsio]. It is the Rust sibling of the [**Python
`priwo`**][priwo-py][^1]. If you find a bug, feel free to open an
[issue][issues]. If you would like to suggest support for any data format(s) I
have missed, or suggest a feature, get in touch!

<h2>Installing</h2>

`priwo` is not on [crates.io][crates] yet. Until it is, you can add it to your
project straight from GitHub:

```bash
cargo add --git https://github.com/astrogewgaw/priwo.rs priwo
```

<h2>Using</h2>

Every format works the same way:

```rust
use priwo::sigproc::Filterbank;
use priwo::DynArray2;

let fil = Filterbank::read("obs.fil")?;
println!("{} channels × {} samples", fil.nchans(), fil.nsamples());
if let DynArray2::U8(data) = &fil.data {
    // data has shape (nchans, nsamples), and the type it has on disk.
}
fil.write("copy.fil")?; // byte-identical to obs.fil
```

Text formats keep every value exactly as it was written, and only reformat what
you change:

```rust
use priwo::timing::{ParFile, TimFile};

let mut par = ParFile::read("J1713+0747.par")?;
let tzrmjd = par.mjd("TZRMJD").unwrap(); // full precision
par.set("DM", "15.9917");                // only this line changes
par.write("new.par")?;

let tim = TimFile::read("J1713+0747.tim")?;
for toa in tim.toas() {
    println!("{} ± {} µs, {:?}", toa.mjd, toa.error, toa.flag("fe"));
}
```

PSRFITS files are read whole, so every table survives a round-trip:

```rust
use priwo::psrfits::{PsrFits, SearchData};

let fits = PsrFits::read("obs.sf")?;
println!("{:?} at MJD {}", fits.obs_mode(), fits.start_mjd().unwrap());
if let SearchData::U8(data) = fits.search_data()? {
    // data has shape (nsub, nsblk, npol, nchan); 1-, 2- and 4-bit samples
    // are unpacked for you.
}
```

| Module | Formats | Types |
| --- | --- | --- |
| `sigproc` | headers, filterbanks, time series | `SigprocHeader`, `Filterbank`, `TimeSeries` |
| `presto` | `*.inf`, `*.dat`, `*.fft`, `*.pfd`, `*.bestprof` | `Inf`, `Dat`, `Fft`, `Pfd`, `Bestprof` |
| `timing` | `*.par`, `*.tim`, polycos, `resid2.tmp` | `ParFile`, `TimFile`, `Polycos`, `Residuals` |
| `psrfits` | PSRFITS search and fold mode | `PsrFits` |
| `gmrt` | GMRT raw data, `.hdr` and `.ahdr` headers (only `.ahdr` is written) | `GmrtRaw`, `Record` |
| `spotlight` | SPOTLIGHT beam headers | `Record` |
| `fits` | FITS headers, HDUs and binary tables | `FitsFile` |

<h2>Developing</h2>

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```

Most of the test files live in the Python `priwo`'s [`tests/data`][priwo-data],
along with the expected values (`tests/data/expected`) that the Python, C++ and
Rust `priwo` all check (`tests/conformance.rs`).
By default the tests look for a checkout of it next to this one
(`../../py/priwo/tests/data`); set `PRIWO_TEST_DATA` to use another location.
Files the Python `priwo` lacks, such as real search-mode and fold-mode PSRFITS
files, are in this repository's [`tests/data`](tests/data), along with where
they came from. Set `PRIWO_FITS_SAMPLE` to any FITS file to also check a
byte-exact round-trip of it.

<br/>

[^1]:
    The two follow the same idea (one format, one read, one write), but are
    independent implementations: this crate is not a binding to the Python
    one, or the other way around.

</div>
</div>

[gitmoji]: https://gitmoji.dev
[crates]: https://crates.io
[ndarray]: https://github.com/rust-ndarray/ndarray
[num-complex]: https://github.com/rust-num/num-complex
[thiserror]: https://github.com/dtolnay/thiserror
[cfitsio]: https://heasarc.gsfc.nasa.gov/fitsio
[tempo]: https://tempo.sourceforge.net
[tempo2]: https://bitbucket.org/psrsoft/tempo2
[sigproc]: https://github.com/SixByNine/sigproc
[priwo]: https://github.com/astrogewgaw/priwo.rs
[priwo-py]: https://github.com/astrogewgaw/priwo
[priwo-data]: https://github.com/astrogewgaw/priwo/tree/main/tests/data
[presto]: https://github.com/scottransom/presto
[your]: https://github.com/thepetabyteproject/your
[issues]: https://github.com/astrogewgaw/priwo.rs/issues
[actions]: https://github.com/astrogewgaw/priwo.rs/actions
[dependency_hell]: https://en.wikipedia.org/wiki/Dependency_hell
[psrfits]: https://www.atnf.csiro.au/research/pulsar/psrfits_definition/Psrfits.html
[stars-badge]: https://img.shields.io/github/stars/astrogewgaw/priwo.rs?style=for-the-badge
[issues-badge]: https://img.shields.io/github/issues/astrogewgaw/priwo.rs?style=for-the-badge
[license-badge]: https://img.shields.io/github/license/astrogewgaw/priwo.rs?style=for-the-badge
[gitmoji-badge]: https://img.shields.io/badge/gitmoji-%20😜%20😍-FFDD67.svg?style=for-the-badge
[tests-badge]: https://img.shields.io/github/actions/workflow/status/astrogewgaw/priwo.rs/ci.yml?branch=main&label=tests&style=for-the-badge
[gmrt]: https://www.gmrt.ncra.tifr.res.in
[spotlight]: https://spotlight.ncra.tifr.res.in
