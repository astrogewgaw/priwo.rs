//! SPOTLIGHT beam headers: `key = value` lines like the GMRT ASCII header, and
//! a table of beam coordinates on lines that start with a space or `#`.
//!
//! In a [`Record`], `f0`, `df`, `fl`, `fh` and `bw` are in MHz and `dt` is in
//! microseconds. The file has `f0` and `df` in Hz.

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::gmrt::{
    HZ_PER_MHZ, SPOTLIGHT, add_band, add_datetime, format_line, parse_equals, require,
    require_keys, wrong_type,
};
use crate::io::write_file;
use crate::record::{Record, Value};

const MAX_BEAM_INDEX: f64 = 1e9;
const BEAM_NAMES: [&str; 4] = ["ra", "dec", "bmidx", "bmsubidx"];

/// Parse a SPOTLIGHT header. `beams` holds the `ra`, `dec`, `bmidx` and
/// `bmsubidx` of every beam, and `coords` those of the last one. Text keeps its
/// trailing spaces, if any.
pub fn parse_header(text: &str) -> Result<Record> {
    let (mut h, extras) = parse_equals(text, SPOTLIGHT, "SPOTLIGHT header")?;
    require(&h, "SPOTLIGHT header")?;
    if h.str("istdate").is_none() {
        return Err(Error::Missing("istdate".into()));
    }
    if h.str("isttime").is_none() {
        return Err(Error::Missing("isttime".into()));
    }
    if h.i64("nbeams").is_none() {
        return Err(Error::Missing("nbeams".into()));
    }
    for name in ["f0", "df"] {
        let hz = h.f64(name).ok_or_else(|| wrong_type(name))?;
        h.set(name, Value::Float(hz / HZ_PER_MHZ));
    }
    // add_band derives bw, but the file's own value need not be the same.
    let bw = h.get("bw").cloned();
    add_band(&mut h)?;
    if let Some(bw) = bw {
        h.set("bw", bw);
    }
    // The beam coordinates follow two extra lines.
    let mut beams = Vec::new();
    for line in extras.iter().skip(2) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != 4 {
            return Err(Error::value(
                "coords",
                format!("invalid beam coordinates `{line}`"),
            ));
        }
        let mut beam = Vec::new();
        for (name, field) in BEAM_NAMES.iter().zip(fields) {
            let v: f64 = field
                .parse()
                .map_err(|_| Error::value(*name, format!("cannot parse `{field}`")))?;
            beam.push((name.to_string(), v));
        }
        beams.push(beam);
    }
    h.set(
        "coords",
        Value::Map(beams.last().cloned().unwrap_or_default()),
    );
    h.set("beams", Value::MapList(beams));
    add_datetime(&mut h)?;
    Ok(h)
}

/// Read a SPOTLIGHT header.
pub fn read_header(path: impl AsRef<Path>) -> Result<Record> {
    parse_header(&fs::read_to_string(path)?)
}

fn format_beam(beam: &[(String, f64)]) -> Result<String> {
    let mut v = [0.0; 4];
    for (i, name) in BEAM_NAMES.iter().enumerate() {
        v[i] = beam
            .iter()
            .find(|(k, _)| k == name)
            .ok_or_else(|| Error::Missing(format!("{name} of a beam")))?
            .1;
        let is_index = i >= 2;
        if !v[i].is_finite() || (is_index && (v[i].fract() != 0.0 || v[i].abs() > MAX_BEAM_INDEX)) {
            return Err(Error::value(*name, "invalid value in a beam"));
        }
    }
    let line = format!(
        "{:15.10} {:15.10}      {:3}         {:3}\n",
        v[0], v[1], v[2] as i64, v[3] as i64
    );
    // Only the leading space tells a beam from a `key = value` line.
    if !line.starts_with(' ') {
        return Err(Error::value("ra", "out of range in a beam"));
    }
    Ok(line)
}

/// Format a header in the layout of SPOTLIGHT's own tools.
///
/// The keys and units are those of [`parse_header`]. `f0`, `df`, `nf`, `dt`,
/// `nbits`, `nbeams`, `istdate` and `isttime` are required; other fields are
/// left out if they are absent. Channel 0 is the highest if `f0` equals `fh`
/// or `df` is negative, else the lowest. Without `beams`, the single beam in
/// `coords` is written.
pub fn format_header(header: &Record) -> Result<String> {
    require_keys(
        header,
        &[
            "f0", "df", "nf", "dt", "nbits", "nbeams", "istdate", "isttime",
        ],
    )?;
    if header.get("nbeams") == Some(&Value::None) {
        return Err(wrong_type("nbeams"));
    }
    let beams = match (header.get("beams"), header.get("coords")) {
        (Some(Value::MapList(beams)), _) => beams.clone(),
        (Some(_), _) => return Err(wrong_type("beams")),
        (None, Some(Value::Map(beam))) if beam.is_empty() => Vec::new(),
        (None, Some(Value::Map(beam))) => vec![beam.clone()],
        (None, Some(_)) => return Err(wrong_type("coords")),
        (None, None) => Vec::new(),
    };
    let mut out = String::new();
    for &(label, key, kind) in SPOTLIGHT {
        if key == "nbaselines" {
            out.push_str("## -------------------------------------------------------\n");
        } else if key == "istdate" {
            out.push_str("## -         RA             DEC   BM-Idx   BM-SubIdx\n");
            for beam in &beams {
                out.push_str(&format_beam(beam)?);
            }
        }
        if let Some(value) = header.get(key) {
            out.push_str(&format_line(header, (label, key, kind), value, 1.0)?);
        }
    }
    Ok(out)
}

/// Write a SPOTLIGHT header; see [`format_header`].
pub fn write_header(header: &Record, path: impl AsRef<Path>) -> Result<()> {
    write_file(path.as_ref(), format_header(header)?.as_bytes())
}
