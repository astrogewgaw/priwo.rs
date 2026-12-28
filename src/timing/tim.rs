//! Times of arrival (`.tim` files) in the Princeton, Parkes, ITOA and TEMPO2
//! formats.
//!
//! Column layouts follow the TEMPO reference manual
//! (<https://tempo.sourceforge.net/ref_man_sections/toa.txt>); line types are
//! told apart the way PINT does (`pint.toa._toa_format`). Every line is kept,
//! and a TOA line is reformatted only if its TOA was changed, so a file that
//! is read and written back is byte-identical.

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::io::write_file;
use crate::mjd::Mjd;
use crate::text::{LineStyle, cols, is_token, join_lines, split_lines, utf8};

/// The format of a TOA line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimFormat {
    /// Fixed columns; one-character site code in column 1.
    Princeton,
    /// Fixed columns; blank column 1, decimal point in column 42.
    Parkes,
    /// Fixed columns; decimal point in column 15, two-character site code.
    Itoa,
    /// Whitespace-separated fields and `-flag value` pairs, after `FORMAT 1`.
    Tempo2,
}

/// A time of arrival.
#[derive(Debug, Clone)]
pub struct Toa {
    /// The line's format.
    pub format: TimFormat,
    /// The name (of the profile or data file, or the pulsar for ITOA).
    pub name: String,
    /// Observing frequency (MHz).
    pub freq: f64,
    /// The TOA.
    pub mjd: Mjd,
    /// Uncertainty (µs).
    pub error: f64,
    /// Observatory code.
    pub site: String,
    /// DM correction (pc cm^-3), for Princeton and ITOA lines.
    pub dm_offset: Option<f64>,
    /// Phase offset (turns), for Parkes lines.
    pub phase_offset: Option<f64>,
    /// TEMPO2 flags, in order: `("-fe", "L-wide")` is stored as
    /// `("fe", "L-wide")`.
    pub flags: Vec<(String, String)>,
    /// Digits after the decimal point to write the MJD with.
    pub mjd_decimals: usize,
    raw: Option<String>,
}

/// Compares the TOAs; the original text of the line is not compared.
impl PartialEq for Toa {
    fn eq(&self, o: &Self) -> bool {
        self.format == o.format
            && self.name == o.name
            && self.freq == o.freq
            && self.mjd == o.mjd
            && self.error == o.error
            && self.site == o.site
            && self.dm_offset == o.dm_offset
            && self.phase_offset == o.phase_offset
            && self.flags == o.flags
            && self.mjd_decimals == o.mjd_decimals
    }
}

/// One line of a `.tim` file.
#[derive(Debug, Clone, PartialEq)]
pub enum TimLine {
    /// A TOA.
    Toa(Toa),
    /// A command such as `FORMAT 1`, `MODE 1`, `JUMP`, `TIME 0.5`, `EFAC 2`
    /// or `INCLUDE other.tim` (included files are not read), kept verbatim.
    Command(String),
    /// A comment (`C …`, `#…`), kept verbatim.
    Comment(String),
    /// A blank line, kept verbatim.
    Blank(String),
}

/// Commands recognised in `.tim` files (TEMPO and TEMPO2).
const COMMANDS: &[&str] = &[
    "DITHER", "EFAC", "EMAX", "EMAP", "EMIN", "EQUAD", "FMAX", "FMIN", "INCLUDE", "INFO", "JUMP",
    "MODE", "NOSKIP", "PHA1", "PHA2", "PHASE", "SEARCH", "SIGMA", "SIM", "SKIP", "TIME", "TRACK",
    "ZAWGT", "FORMAT", "END",
];

fn is_command(line: &str) -> bool {
    let first = line.split_whitespace().next().unwrap_or("");
    COMMANDS.iter().any(|c| first.eq_ignore_ascii_case(c))
}

fn is_comment(line: &str) -> bool {
    line.starts_with("C ")
        || line.starts_with("c ")
        || line.starts_with('#')
        || line.starts_with("CC ")
        || line == "C"
}

fn is_princeton(line: &str) -> bool {
    let b = line.as_bytes();
    b.len() >= 2
        && b[1] == b' '
        && (b[0].is_ascii_digit() || b[0].is_ascii_lowercase() || b[0] == b'@')
}

fn decimals(s: &str) -> usize {
    s.trim().split_once('.').map_or(0, |(_, f)| f.len())
}

fn num(s: &str, what: &str, line: usize) -> Result<f64> {
    let t = s.trim();
    t.parse()
        .map_err(|_| Error::parse(line, format!("cannot parse {what} `{t}`")))
}

fn opt_num(s: &str, what: &str, line: usize) -> Result<Option<f64>> {
    if s.trim().is_empty() {
        Ok(None)
    } else {
        num(s, what, line).map(Some)
    }
}

fn mjd(s: &str, line: usize) -> Result<(Mjd, usize)> {
    let m = Mjd::parse(s)
        .map_err(|_| Error::parse(line, format!("cannot parse TOA `{}`", s.trim())))?;
    Ok((m, decimals(s)))
}

fn fit(s: &str, width: usize, what: &str) -> Result<()> {
    if s.len() > width {
        return Err(Error::value(
            what,
            format!("`{s}` is wider than {width} columns"),
        ));
    }
    Ok(())
}

/// `v` in a column of a fixed-column format.
fn column(v: f64, width: usize, decimals: usize, what: &str) -> Result<String> {
    let s = format!("{v:width$.decimals$}");
    fit(&s, width, what)?;
    Ok(s)
}

/// An uncertainty in a fixed column, which must not become zero.
fn error_column(v: f64, width: usize) -> Result<String> {
    let s = column(v, width, 2, "uncertainty")?;
    if v != 0.0 && s.trim().parse() == Ok(0.0) {
        return Err(Error::value(
            "uncertainty",
            format!("{v} is too small for this TOA format"),
        ));
    }
    Ok(s)
}

/// `v` with at least `decimals` decimals, and as many more as it takes to read
/// back the same number.
fn at_least(v: f64, decimals: usize) -> String {
    let s = v.to_string();
    if self::decimals(&s) >= decimals {
        s
    } else {
        format!("{v:.decimals$}")
    }
}

impl Toa {
    /// Parse a TOA line in a known format. `no` is the line number, for
    /// error messages.
    pub fn parse(line: &str, format: TimFormat, no: usize) -> Result<Self> {
        let mut t = Toa {
            format,
            name: String::new(),
            freq: 0.0,
            mjd: Mjd::default(),
            error: 0.0,
            site: String::new(),
            dm_offset: None,
            phase_offset: None,
            flags: Vec::new(),
            mjd_decimals: 0,
            raw: Some(line.to_string()),
        };
        match format {
            TimFormat::Princeton => {
                t.site = cols(line, 0, 1).to_string();
                t.name = cols(line, 2, 15).trim().to_string();
                t.freq = num(cols(line, 15, 24), "frequency", no)?;
                (t.mjd, t.mjd_decimals) = mjd(cols(line, 24, 44), no)?;
                t.error = num(cols(line, 44, 53), "uncertainty", no)?;
                t.dm_offset = opt_num(cols(line, 68, 78), "DM correction", no)?;
            }
            TimFormat::Parkes => {
                t.name = cols(line, 1, 25).trim().to_string();
                t.freq = num(cols(line, 25, 34), "frequency", no)?;
                (t.mjd, t.mjd_decimals) = mjd(cols(line, 34, 55), no)?;
                t.phase_offset = opt_num(cols(line, 55, 63), "phase offset", no)?;
                t.error = num(cols(line, 63, 71), "uncertainty", no)?;
                t.site = cols(line, 79, 80).to_string();
            }
            TimFormat::Itoa => {
                t.name = cols(line, 0, 9).trim().to_string();
                (t.mjd, t.mjd_decimals) = mjd(cols(line, 9, 28), no)?;
                t.error = num(cols(line, 28, 34), "uncertainty", no)?;
                t.freq = num(cols(line, 34, 45), "frequency", no)?;
                t.dm_offset = opt_num(cols(line, 45, 55), "DM correction", no)?;
                t.site = cols(line, 57, 59).trim().to_string();
            }
            TimFormat::Tempo2 => {
                let toks: Vec<&str> = line.split_whitespace().collect();
                if toks.len() < 5 {
                    return Err(Error::parse(no, "a TEMPO2 TOA needs at least 5 fields"));
                }
                t.name = toks[0].to_string();
                t.freq = num(toks[1], "frequency", no)?;
                (t.mjd, t.mjd_decimals) = mjd(toks[2], no)?;
                t.error = num(toks[3], "uncertainty", no)?;
                t.site = toks[4].to_string();
                let mut rest = toks[5..].iter();
                while let Some(k) = rest.next() {
                    let key = k
                        .strip_prefix('-')
                        .filter(|k| !k.is_empty() && k.parse::<f64>().is_err())
                        .ok_or_else(|| {
                            Error::parse(no, format!("expected a -flag, found `{k}`"))
                        })?;
                    let val = rest.next().map_or("", |v| v);
                    t.flags.push((key.to_string(), val.to_string()));
                }
            }
        }
        Ok(t)
    }

    /// The value of a TEMPO2 flag (without its `-`).
    pub fn flag(&self, key: &str) -> Option<&str> {
        self.flags
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// Format the TOA. A TOA that was read and not changed is written
    /// exactly as it was; otherwise it is formatted afresh, and an error is
    /// returned rather than shifting columns if a field does not fit.
    pub fn to_line(&self) -> Result<String> {
        if let Some(raw) = &self.raw
            && Toa::parse(raw, self.format, 0).ok().as_ref() == Some(self)
        {
            return Ok(raw.clone());
        }
        self.mjd.check("TOA")?;
        // The most decimals that fit in the columns.
        let most = match self.format {
            TimFormat::Princeton => 14,
            TimFormat::Parkes | TimFormat::Itoa => 13,
            TimFormat::Tempo2 => usize::MAX,
        };
        let m = self.mjd.format(self.mjd_decimals.clamp(1, most));
        Ok(match self.format {
            TimFormat::Princeton => {
                fit(&self.site, 1, "site")?;
                if self.site.is_empty() {
                    return Err(Error::value("site", "a Princeton TOA needs a site code"));
                }
                fit(&self.name, 13, "name")?;
                fit(&m, 20, "TOA")?;
                let mut s = format!(
                    "{} {:<13}{}{:>20}{}",
                    self.site,
                    self.name,
                    column(self.freq, 9, 3, "frequency")?,
                    m,
                    error_column(self.error, 9)?
                );
                if let Some(dm) = self.dm_offset {
                    s.push_str(&format!("{:15}{}", "", column(dm, 10, 4, "DM correction")?));
                }
                s
            }
            TimFormat::Parkes => {
                fit(&self.site, 1, "site")?;
                fit(&self.name, 24, "name")?;
                let (ip, fp) = m.split_once('.').unwrap_or((&m, ""));
                fit(ip, 7, "TOA")?;
                let toa = format!("{ip:>7}.{fp:<13.13}");
                format!(
                    " {:<24}{}{}{}{}{:8}{}",
                    self.name,
                    column(self.freq, 9, 3, "frequency")?,
                    toa,
                    column(self.phase_offset.unwrap_or(0.0), 8, 2, "phase offset")?,
                    error_column(self.error, 8)?,
                    "",
                    self.site
                )
            }
            TimFormat::Itoa => {
                fit(&self.site, 2, "site")?;
                fit(&self.name, 9, "name")?;
                let (ip, fp) = m.split_once('.').unwrap_or((&m, ""));
                fit(ip, 5, "TOA")?;
                let toa = format!("{ip:>5}.{fp:<13.13}");
                format!(
                    "{:<9}{}{}{}{}  {:<2}",
                    self.name,
                    toa,
                    error_column(self.error, 6)?,
                    column(self.freq, 11, 4, "frequency")?,
                    column(self.dm_offset.unwrap_or(0.0), 10, 6, "DM correction")?,
                    self.site
                )
            }
            TimFormat::Tempo2 => {
                if !is_token(&self.name) || !is_token(&self.site) {
                    return Err(Error::value(
                        "TOA",
                        "TEMPO2 TOAs need a name and a site, without spaces",
                    ));
                }
                let mut s = format!(
                    "{} {} {} {} {}",
                    self.name,
                    at_least(self.freq, 6),
                    m,
                    at_least(self.error, 3),
                    self.site
                );
                for (i, (k, v)) in self.flags.iter().enumerate() {
                    // Only the last flag may lack a value.
                    let no_value = v.is_empty() && i + 1 == self.flags.len();
                    if !is_token(k) || !(is_token(v) || no_value) {
                        return Err(Error::value(
                            format!("-{k}"),
                            "flags and their values must be non-empty, without spaces",
                        ));
                    }
                    s.push_str(&format!(" -{k} {v}"));
                }
                s
            }
        })
    }
}

/// A `.tim` file.
#[derive(Debug, Clone, PartialEq)]
pub struct TimFile {
    /// The lines, in order.
    pub lines: Vec<TimLine>,
    /// Line endings.
    pub style: LineStyle,
}

impl Default for TimFile {
    fn default() -> Self {
        TimFile {
            lines: Vec::new(),
            style: LineStyle::unix(),
        }
    }
}

impl TimFile {
    /// Parse a `.tim` file.
    pub fn parse(text: &str) -> Result<Self> {
        let (raw, style) = split_lines(text);
        let mut tempo2 = false;
        let mut lines = Vec::with_capacity(raw.len());
        for (i, l) in raw.into_iter().enumerate() {
            let no = i + 1;
            let line = if !tempo2 && is_princeton(l) {
                TimLine::Toa(Toa::parse(l, TimFormat::Princeton, no)?)
            } else if is_comment(l) {
                TimLine::Comment(l.to_string())
            } else if is_command(l) {
                let mut toks = l.split_whitespace();
                if toks
                    .next()
                    .is_some_and(|c| c.eq_ignore_ascii_case("FORMAT"))
                {
                    tempo2 = toks.next() == Some("1");
                }
                TimLine::Command(l.to_string())
            } else if l.trim().is_empty() {
                TimLine::Blank(l.to_string())
            } else if !tempo2 && l.starts_with(' ') && l.as_bytes().get(41) == Some(&b'.') {
                TimLine::Toa(Toa::parse(l, TimFormat::Parkes, no)?)
            } else if tempo2 || l.len() > 80 {
                TimLine::Toa(Toa::parse(l, TimFormat::Tempo2, no)?)
            } else if !l.starts_with(char::is_whitespace)
                && l.as_bytes()
                    .get(1)
                    .is_some_and(|b| !b.is_ascii_whitespace())
                && l.as_bytes().get(14) == Some(&b'.')
            {
                TimLine::Toa(Toa::parse(l, TimFormat::Itoa, no)?)
            } else {
                return Err(Error::parse(no, format!("unrecognised line `{l}`")));
            };
            lines.push(line);
        }
        Ok(TimFile { lines, style })
    }

    /// Parse a `.tim` file from bytes.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        Self::parse(&utf8(buf, "tim file")?)
    }

    /// Read a `.tim` file. `INCLUDE`d files are not read.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&fs::read(path)?)
    }

    /// Format the file.
    pub fn to_text(&self) -> Result<String> {
        let lines = self
            .lines
            .iter()
            .map(|l| match l {
                TimLine::Toa(t) => t.to_line(),
                TimLine::Command(s) | TimLine::Comment(s) | TimLine::Blank(s) => Ok(s.clone()),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(join_lines(&lines, self.style))
    }

    /// Encode the file.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.to_text()?.into_bytes())
    }

    /// Write the file. Nothing is written if a TOA cannot be formatted.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_file(path.as_ref(), &self.to_bytes()?)
    }

    /// Every TOA, in order.
    pub fn toas(&self) -> impl Iterator<Item = &Toa> {
        self.lines.iter().filter_map(|l| match l {
            TimLine::Toa(t) => Some(t),
            _ => None,
        })
    }

    /// Mutable access to every TOA.
    pub fn toas_mut(&mut self) -> impl Iterator<Item = &mut Toa> {
        self.lines.iter_mut().filter_map(|l| match l {
            TimLine::Toa(t) => Some(t),
            _ => None,
        })
    }
}
