//! SPOTLIGHT beam headers: `key = value` lines like the GMRT ASCII header,
//! followed by beam coordinates on lines that start with a space or `#`.
//! Writing SPOTLIGHT headers is not supported yet.

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::gmrt::{SPOTLIGHT, add_band, add_datetime, parse_equals, require};
use crate::record::{Record, Value};

/// Parse a SPOTLIGHT header. `coords` holds the `ra`, `dec`, `bmidx` and
/// `bmsubidx` of the beam, from the last coordinate line.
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
    add_band(&mut h)?;
    // The beam coordinates follow two extra lines; the last line wins.
    let mut coords = Vec::new();
    for line in extras.iter().skip(2) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != 4 {
            return Err(Error::value(
                "coords",
                format!("invalid beam coordinates `{line}`"),
            ));
        }
        coords.clear();
        for (name, field) in ["ra", "dec", "bmidx", "bmsubidx"].iter().zip(fields) {
            let v: f64 = field
                .parse()
                .map_err(|_| Error::value(*name, format!("cannot parse `{field}`")))?;
            coords.push((name.to_string(), v));
        }
    }
    h.set("coords", Value::Map(coords));
    add_datetime(&mut h)?;
    Ok(h)
}

/// Read a SPOTLIGHT header.
pub fn read_header(path: impl AsRef<Path>) -> Result<Record> {
    parse_header(&fs::read_to_string(path)?)
}

/// Writing SPOTLIGHT headers is not supported yet.
pub fn write_header(_header: &Record, _path: impl AsRef<Path>) -> Result<()> {
    Err(Error::Unsupported("writing SPOTLIGHT headers".into()))
}
