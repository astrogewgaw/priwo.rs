//! GMRT raw data and headers.
//!
//! GMRT raw filterbank data is stored sample-major (for each sample, every
//! channel) and described by a header next to it: a `key : value` header
//! (`<file>.hdr`) or a `key = value` ASCII header (`<file>.ahdr`).
//! Frequencies are returned in MHz, and the derived fields `fl`, `fh`, `bw`
//! and `istdatetime` are added. Writing GMRT files is not supported yet.

use std::fs;
use std::path::{Path, PathBuf};

use ndarray::{Array2, ShapeBuilder};

use crate::array::DynArray2;
use crate::error::{Error, Result};
use crate::record::{Record, Value};

#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Str,
    Int,
    Float,
    Pol,
    FloatList,
    Bool,
    NullableFloat,
    NullableInt,
    StrList,
    Mask,
}

const HDR: &[(&str, &str, Kind)] = &[
    ("Site", "site", Kind::Str),
    ("Observer", "observer", Kind::Str),
    ("Proposal", "proposal", Kind::Str),
    ("Array Mode", "beammode", Kind::Str),
    ("Observing Mode", "obsmode", Kind::Str),
    ("Date", "istdate", Kind::Str),
    ("Num Antennas", "nant", Kind::Int),
    ("Antenna List", "antlist", Kind::Str),
    ("Num Channels", "nf", Kind::Int),
    ("Channel width", "df", Kind::Float),
    ("Frequency Ch.1", "f0", Kind::Float),
    ("Num bits/sample", "nbits", Kind::Int),
    ("MJD", "mjdi", Kind::Float),
    ("UTC", "isttime", Kind::Str),
    ("Source", "source", Kind::Str),
    ("Coordinates", "coords", Kind::Str),
    ("Obs. Length", "obslen", Kind::Int),
    ("Bad Channels", "badchans", Kind::Str),
    ("Bit shift value", "bitshift", Kind::Int),
    ("Sampling Time", "dt", Kind::Float),
    ("Polarizations", "npol", Kind::Pol),
    ("Drift Rate", "driftrates", Kind::FloatList),
];

const AHDR: &[(&str, &str, Kind)] = &[
    ("Header file", "fname", Kind::Str),
    ("Beam ID", "beamid", Kind::Int),
    ("Host ID", "hostid", Kind::Int),
    ("Host name", "hostname", Kind::Str),
    ("GTAC code", "gtaccode", Kind::Str),
    ("Observer", "observer", Kind::Str),
    ("GTAC title", "gtactitle", Kind::Str),
    ("Source", "source", Kind::Str),
    ("Source RA (Rad)", "ra", Kind::Float),
    ("Source DEC (Rad)", "dec", Kind::Float),
    ("Channels", "nf", Kind::Int),
    ("Bandwidth (MHz)", "bw", Kind::Float),
    ("Frequency Ch.1  (Hz)", "f0", Kind::Float),
    ("Channel width (Hz)", "df", Kind::Float),
    ("Sampling time  (uSec)", "dt", Kind::Float),
    ("Antenna mask pol1", "maskX", Kind::Mask),
    ("Antennas pol1", "antX", Kind::StrList),
    ("Antenna mask pol2", "maskY", Kind::Mask),
    ("Antennas pol2", "antY", Kind::StrList),
    ("Beam mode", "beammode", Kind::Str),
    ("No. of stokes", "npol", Kind::Int),
    ("Num bits/sample", "nbits", Kind::Int),
    ("De-Disperion DM", "dm", Kind::NullableFloat),
    ("PFB", "pfb", Kind::Bool),
    ("PFB number of taps", "pfbtaps", Kind::NullableFloat),
    ("WALSH", "walsh", Kind::Bool),
    ("Broad-band RFI Filter", "rfifilter", Kind::Bool),
    ("Date", "istdate", Kind::Str),
    ("IST Time", "isttime", Kind::Str),
];

pub(crate) const SPOTLIGHT: &[(&str, &str, Kind)] = &[
    ("Header file", "fname", Kind::Str),
    ("Beam ID", "beamid", Kind::Int),
    ("Host ID", "hostid", Kind::Int),
    ("Host name", "hostname", Kind::Str),
    ("GTAC code", "gtaccode", Kind::Str),
    ("Observer", "observer", Kind::Str),
    ("GTAC title", "gtactitle", Kind::Str),
    ("Source", "source", Kind::Str),
    ("Source RA (Rad)", "ra", Kind::Float),
    ("Source DEC (Rad)", "dec", Kind::Float),
    ("Channels", "nf", Kind::Int),
    ("Bandwidth (MHz)", "bw", Kind::Float),
    ("Channel width (Hz)", "df", Kind::Float),
    ("Frequency Ch. 0  (Hz)", "f0", Kind::Float),
    ("Sampling time  (uSec)", "dt", Kind::Float),
    ("Antennas pol1", "antX", Kind::StrList),
    ("Antennas pol2", "antY", Kind::StrList),
    ("Antenna mask pol1", "maskX", Kind::Mask),
    ("Antenna mask pol2", "maskY", Kind::Mask),
    ("Beam mode", "beammode", Kind::Str),
    ("No. of stokes", "npol", Kind::Int),
    ("Num bits/sample", "nbits", Kind::Int),
    ("De-Disperion DM", "dm", Kind::NullableFloat),
    ("Total No. of Beams", "nbeams", Kind::NullableInt),
    ("No. of PC Baselines", "nbaselines", Kind::NullableInt),
    (
        "Total No. of Beams/host",
        "nbeamsperhost",
        Kind::NullableInt,
    ),
    ("Date", "istdate", Kind::Str),
    ("IST Time", "isttime", Kind::Str),
];

fn lookup(
    table: &'static [(&'static str, &'static str, Kind)],
    label: &str,
) -> Option<(&'static str, Kind)> {
    table
        .iter()
        .find(|(l, _, _)| *l == label)
        .map(|(_, n, k)| (*n, *k))
}

fn num<T: std::str::FromStr>(s: &str, label: &str) -> Result<T> {
    s.trim()
        .parse()
        .map_err(|_| Error::value(label, format!("cannot parse `{s}`")))
}

/// numpy.binary_repr of an integer written as `0x…`, `0o…`, `0b…` or decimal.
pub(crate) fn mask(s: &str) -> Result<Vec<bool>> {
    let t = s.trim();
    let bad = || Error::value("antenna mask", format!("cannot parse `{s}`"));
    let lower = t.to_ascii_lowercase();
    let (radix, digits) = if let Some(d) = lower.strip_prefix("0x") {
        (16, d)
    } else if let Some(d) = lower.strip_prefix("0o") {
        (8, d)
    } else if let Some(d) = lower.strip_prefix("0b") {
        (2, d)
    } else {
        (10, lower.as_str())
    };
    let v = u64::from_str_radix(digits, radix).map_err(|_| bad())?;
    if v == 0 {
        return Ok(vec![false]);
    }
    Ok(format!("{v:b}").bytes().map(|b| b == b'1').collect())
}

fn convert(kind: Kind, value: &str, label: &str) -> Result<Value> {
    Ok(match kind {
        Kind::Str => Value::Str(value.to_string()),
        Kind::Int => Value::Int(num(value, label)?),
        Kind::Float => Value::Float(num(value, label)?),
        Kind::Pol => Value::Int(if value == "Total I" { 1 } else { 4 }),
        Kind::FloatList => Value::FloatList(
            value
                .split(',')
                .map(|v| num(v, label))
                .collect::<Result<_>>()?,
        ),
        Kind::Bool => Value::Bool(value == "ON"),
        Kind::NullableFloat if value == "NA" => Value::None,
        Kind::NullableFloat => Value::Float(num(value, label)?),
        Kind::NullableInt if value == "NA" => Value::None,
        Kind::NullableInt => Value::Int(num(value, label)?),
        Kind::StrList => Value::StrList(value.split_whitespace().map(String::from).collect()),
        Kind::Mask => Value::BoolList(mask(value)?),
    })
}

/// Parses `label = value` lines (the ASCII and SPOTLIGHT headers). Lines
/// starting with `#` or a space are returned as extras.
pub(crate) fn parse_equals(
    text: &str,
    table: &'static [(&'static str, &'static str, Kind)],
    what: &str,
) -> Result<(Record, Vec<String>)> {
    let mut h = Record::default();
    let mut extras = Vec::new();
    for line in text.lines() {
        if line.starts_with('#') || line.starts_with(' ') {
            extras.push(line.to_string());
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('=').collect();
        if parts.len() != 2 {
            return Err(Error::value(what, format!("invalid line `{line}`")));
        }
        let label = parts[0].trim();
        if let Some((name, kind)) = lookup(table, label) {
            h.set(name, convert(kind, parts[1].trim(), label)?);
        }
    }
    Ok((h, extras))
}

pub(crate) fn require(h: &Record, what: &str) -> Result<()> {
    if h.fields.is_empty() {
        return Err(Error::value(what, "failed to read header"));
    }
    for name in ["f0", "df", "nf", "dt", "nbits"] {
        if h.get(name).is_none() {
            return Err(Error::Missing(name.into()));
        }
    }
    Ok(())
}

/// Adds `fl`, `fh` and `bw` from `f0`, `df` and `nf`, and makes `df` positive.
pub(crate) fn add_band(h: &mut Record) -> Result<()> {
    let (Some(f0), Some(df), Some(nf)) = (h.f64("f0"), h.f64("df"), h.i64("nf")) else {
        return Err(Error::value("f0/df/nf", "wrong type"));
    };
    let width = df.abs();
    let bw = nf as f64 * width;
    if df < 0.0 {
        h.set("fh", Value::Float(f0));
        h.set("df", Value::Float(width));
        h.set("bw", Value::Float(bw));
        h.set("fl", Value::Float(f0 - bw + 0.5 * width));
    } else {
        h.set("fl", Value::Float(f0));
        h.set("bw", Value::Float(bw));
        h.set("fh", Value::Float(f0 + bw - 0.5 * width));
    }
    Ok(())
}

/// Adds `istdatetime` from `istdate` and `isttime`.
pub(crate) fn add_datetime(h: &mut Record) -> Result<()> {
    let date = h
        .str("istdate")
        .ok_or_else(|| Error::Missing("istdate".into()))?
        .to_string();
    let time = h
        .str("isttime")
        .ok_or_else(|| Error::Missing("isttime".into()))?
        .to_string();
    // Drop the last three characters of the time (sub-millisecond digits).
    let clock = time.get(..time.len().saturating_sub(3)).unwrap_or("");
    h.set("istdatetime", Value::Str(format!("{date} {clock}")));
    Ok(())
}

fn split3(s: &str) -> Result<[String; 3]> {
    let p: Vec<&str> = s.split(':').map(str::trim).collect();
    match p.as_slice() {
        [a, b, c] => Ok([a.to_string(), b.to_string(), c.to_string()]),
        _ => Err(Error::value("coords", format!("invalid coordinates `{s}`"))),
    }
}

/// Finds the single ` : ` separator: a colon with whitespace on both sides.
fn colon(line: &str) -> Option<usize> {
    let b = line.as_bytes();
    let mut found = None;
    for i in 1..b.len().saturating_sub(1) {
        if b[i] == b':' && b[i - 1].is_ascii_whitespace() && b[i + 1].is_ascii_whitespace() {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    found
}

/// Parse the `key : value` header of GMRT raw data (`*.raw.hdr`).
pub fn parse_hdr(text: &str) -> Result<Record> {
    let mut h = Record::default();
    for line in text.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let at = colon(line)
            .ok_or_else(|| Error::value("GMRT header", format!("invalid line `{line}`")))?;
        let label = line[..at].trim();
        if let Some((name, kind)) = lookup(HDR, label) {
            h.set(name, convert(kind, line[at + 1..].trim(), label)?);
        }
    }
    require(&h, "GMRT header")?;
    let coords = h
        .str("coords")
        .ok_or_else(|| Error::Missing("coords".into()))?
        .to_string();
    let (ra, dec) = coords
        .split_once(',')
        .filter(|(_, d)| !d.contains(','))
        .ok_or_else(|| Error::value("coords", format!("invalid coordinates `{coords}`")))?;
    let [rh, rm, rs] = split3(ra.trim())?;
    let [dd, dm, ds] = split3(dec.trim())?;
    let ra = format!("{rh}h{rm}m{rs}s");
    let dec = format!("{dd}d{dm}m{ds}s");
    h.set("ra", Value::Str(ra.clone()));
    h.set("dec", Value::Str(dec.clone()));
    h.set("coords", Value::Str(format!("{ra} {dec}")));
    let dt = h
        .f64("dt")
        .ok_or_else(|| Error::value("dt", "wrong type"))?;
    h.set("dt", Value::Float(dt * 1e6));
    add_band(&mut h)?;
    add_datetime(&mut h)?;
    Ok(h)
}

/// Parse a GMRT `key = value` ASCII header (`*.ahdr`).
pub fn parse_ahdr(text: &str) -> Result<Record> {
    let (mut h, _) = parse_equals(text, AHDR, "GMRT ASCII header")?;
    require(&h, "GMRT ASCII header")?;
    if h.str("istdate").is_none() {
        return Err(Error::Missing("istdate".into()));
    }
    if h.str("isttime").is_none() {
        return Err(Error::Missing("isttime".into()));
    }
    // Hz and microseconds to MHz and seconds.
    for key in ["f0", "df", "dt"] {
        let v = h.f64(key).ok_or_else(|| Error::value(key, "wrong type"))?;
        h.set(key, Value::Float(v * 1e-6));
    }
    add_band(&mut h)?;
    add_datetime(&mut h)?;
    Ok(h)
}

/// Read a GMRT raw-data header (`*.raw.hdr`).
pub fn read_hdr(path: impl AsRef<Path>) -> Result<Record> {
    parse_hdr(&fs::read_to_string(path)?)
}

/// Read a GMRT ASCII header (`*.ahdr`).
pub fn read_ahdr(path: impl AsRef<Path>) -> Result<Record> {
    parse_ahdr(&fs::read_to_string(path)?)
}

/// Writing GMRT headers is not supported yet.
pub fn write_hdr(_header: &Record, _path: impl AsRef<Path>) -> Result<()> {
    Err(Error::Unsupported("writing GMRT headers".into()))
}

/// Writing GMRT ASCII headers is not supported yet.
pub fn write_ahdr(_header: &Record, _path: impl AsRef<Path>) -> Result<()> {
    Err(Error::Unsupported("writing GMRT ASCII headers".into()))
}

/// Which header describes the raw data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeaderKind {
    /// `<file>.hdr`, read with [`read_hdr`].
    Hdr,
    /// `<file>.ahdr`, read with [`read_ahdr`].
    Ahdr,
}

/// GMRT raw filterbank data.
#[derive(Debug, Clone, PartialEq)]
pub struct GmrtRaw {
    /// The header.
    pub header: Record,
    /// The data, with shape `(nf, nt)`.
    pub data: DynArray2,
}

fn header_path(path: &Path, kind: HeaderKind) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(match kind {
        HeaderKind::Hdr => ".hdr",
        HeaderKind::Ahdr => ".ahdr",
    });
    PathBuf::from(s)
}

impl GmrtRaw {
    /// Read raw data and its header (`<path>.hdr` or `<path>.ahdr`).
    pub fn read(path: impl AsRef<Path>, kind: HeaderKind) -> Result<Self> {
        let path = path.as_ref();
        let hp = header_path(path, kind);
        let header = match kind {
            HeaderKind::Hdr => read_hdr(hp)?,
            HeaderKind::Ahdr => read_ahdr(hp)?,
        };
        let nf = header
            .i64("nf")
            .filter(|&n| n > 0)
            .ok_or_else(|| Error::value("nf", "missing or not positive"))?
            as usize;
        let nbits = header
            .i64("nbits")
            .ok_or_else(|| Error::Missing("nbits".into()))?;
        let buf = fs::read(path)?;
        macro_rules! shape {
            ($t:ty, $variant:ident) => {{
                let size = std::mem::size_of::<$t>();
                if buf.len() % (nf * size) != 0 {
                    return Err(Error::Truncated("GMRT raw data".into()));
                }
                // GMRT raw data is written by little-endian machines.
                let v: Vec<$t> = buf
                    .chunks_exact(size)
                    .map(|c| <$t>::from_le_bytes(c.try_into().expect("chunk size")))
                    .collect();
                let nt = v.len() / nf;
                DynArray2::$variant(
                    Array2::from_shape_vec((nf, nt).f(), v).expect("length checked above"),
                )
            }};
        }
        let data = match nbits {
            8 => shape!(u8, U8),
            16 => shape!(u16, U16),
            32 => shape!(f32, F32),
            64 => shape!(f64, F64),
            n => {
                return Err(Error::Unsupported(format!(
                    "GMRT raw data with nbits = {n}"
                )));
            }
        };
        Ok(GmrtRaw { header, data })
    }

    /// Writing GMRT raw data is not supported yet.
    pub fn write(&self, _path: impl AsRef<Path>, _kind: HeaderKind) -> Result<()> {
        Err(Error::Unsupported("writing GMRT raw data".into()))
    }
}
