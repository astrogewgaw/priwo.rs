//! TEMPO/TEMPO2/PINT parameter (`.par`) files.
//!
//! A par file is kept line by line, as text. Every value keeps exactly the
//! digits it was written with (`F0` often needs more than an `f64` holds),
//! unknown parameters are kept, and a file that is read and written back is
//! byte-identical. A line is reformatted only if its parameter was changed.
//! Typed accessors parse values on demand.

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::io::write_file;
use crate::mjd::Mjd;
use crate::text::{LineStyle, fortran_f64, join_lines, split_lines, utf8};

/// One line of a par file.
#[derive(Debug, Clone, PartialEq)]
pub enum ParLine {
    /// A parameter.
    Param(Param),
    /// A comment (`#…` or `C …`), kept verbatim.
    Comment(String),
    /// A blank line, kept verbatim (it may hold whitespace).
    Blank(String),
}

/// A parameter line: `NAME [selector] VALUE [FIT [ERROR]] [extra…]`.
#[derive(Debug, Clone)]
pub struct Param {
    /// The parameter name, as written (case is kept).
    pub name: String,
    /// For mask parameters (`JUMP`, `EFAC`, `T2EQUAD`, `ECORR`, …), the
    /// tokens that select the TOAs it applies to: `["-fe", "L-wide"]`,
    /// `["MJD", "50000", "51000"]`, `["TEL", "ao"]`; empty otherwise.
    pub selector: Vec<String>,
    /// The value, exactly as written.
    pub value: String,
    /// The fit flag, as written (usually `0` or `1`).
    pub fit: Option<String>,
    /// The uncertainty, as written.
    pub err: Option<String>,
    /// Any further tokens.
    pub extra: Vec<String>,
    raw: Option<String>,
}

/// Compares the fields; the original text of the line is not compared.
impl PartialEq for Param {
    fn eq(&self, o: &Self) -> bool {
        self.name == o.name
            && self.selector == o.selector
            && self.value == o.value
            && self.fit == o.fit
            && self.err == o.err
            && self.extra == o.extra
    }
}

/// Parameters that take a selector before their value.
fn is_mask(name: &str) -> bool {
    let n = name.to_ascii_uppercase();
    matches!(
        n.as_str(),
        "JUMP"
            | "EFAC"
            | "EQUAD"
            | "T2EFAC"
            | "T2EQUAD"
            | "ECORR"
            | "T2ECORR"
            | "TNECORR"
            | "TNEF"
            | "TNEQ"
            | "DMJUMP"
            | "DMEFAC"
            | "DMEQUAD"
    ) || (n.starts_with("FD") && n.ends_with("JUMP"))
}

fn is_number(s: &str) -> bool {
    fortran_f64(s).is_some()
}

/// Names that mean the same parameter.
const ALIASES: &[&[&str]] = &[
    &["RAJ", "RA"],
    &["DECJ", "DEC"],
    &["ECC", "E"],
    &["ELONG", "LAMBDA"],
    &["ELAT", "BETA"],
    &["PMELONG", "PMLAMBDA"],
    &["PMELAT", "PMBETA"],
    &["PSR", "PSRJ", "PSRB"],
];

fn same_name(a: &str, b: &str) -> bool {
    if a.eq_ignore_ascii_case(b) {
        return true;
    }
    ALIASES.iter().any(|g| {
        g.iter().any(|n| n.eq_ignore_ascii_case(a)) && g.iter().any(|n| n.eq_ignore_ascii_case(b))
    })
}

/// Parse `[-]hh:mm:ss.s` (or `dd:mm:ss.s`) to hours (or degrees).
pub fn parse_sexagesimal(s: &str) -> Option<f64> {
    let s = s.trim();
    let (neg, body) = match s.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    let mut parts = body.split(':');
    let a: f64 = parts.next()?.parse().ok()?;
    let b: f64 = parts.next().map_or(Some(0.0), |p| p.parse().ok())?;
    let c: f64 = parts.next().map_or(Some(0.0), fortran_f64)?;
    if parts.next().is_some() {
        return None;
    }
    let v = a + b / 60.0 + c / 3600.0;
    Some(if neg { -v } else { v })
}

impl Param {
    /// A new parameter with a value and nothing else.
    pub fn new(name: impl Into<String>, value: impl Into<String>) -> Self {
        Param {
            name: name.into(),
            selector: Vec::new(),
            value: value.into(),
            fit: None,
            err: None,
            extra: Vec::new(),
            raw: None,
        }
    }

    /// Parse one parameter line.
    pub fn parse(line: &str) -> Option<Self> {
        let toks: Vec<&str> = line.split_whitespace().collect();
        let (&name, mut rest) = toks.split_first()?;
        let mut selector = Vec::new();
        if is_mask(name) && !rest.is_empty() {
            let t = rest[0];
            let n = if t.starts_with('-') && !is_number(t) {
                2
            } else {
                match t.to_ascii_uppercase().as_str() {
                    "MJD" | "FREQ" => 3,
                    "TEL" | "NAME" => 2,
                    _ => 0,
                }
            };
            let n = n.min(rest.len());
            selector = rest[..n].iter().map(|s| s.to_string()).collect();
            rest = &rest[n..];
        }
        let mut it = rest.iter().map(|s| s.to_string());
        let value = it.next().unwrap_or_default();
        let more: Vec<String> = it.collect();
        let (fit, err, extra) = match more.as_slice() {
            [] => (None, None, vec![]),
            [a] if a.len() == 1 && a.bytes().all(|b| b.is_ascii_digit()) => {
                (Some(a.clone()), None, vec![])
            }
            [a] => (None, Some(a.clone()), vec![]),
            [a, b, rest @ ..] => (Some(a.clone()), Some(b.clone()), rest.to_vec()),
        };
        Some(Param {
            name: name.to_string(),
            selector,
            value,
            fit,
            err,
            extra,
            raw: Some(line.to_string()),
        })
    }

    /// Format the parameter. A parameter that was read and not changed is
    /// written exactly as it was.
    pub fn to_line(&self) -> String {
        if let Some(raw) = &self.raw
            && Param::parse(raw).as_ref() == Some(self)
        {
            return raw.clone();
        }
        let mut head = self.name.clone();
        for s in &self.selector {
            head.push(' ');
            head.push_str(s);
        }
        let mut s = format!("{head:<15} {:>25}", self.value);
        if let Some(f) = &self.fit {
            s.push_str(&format!(" {f:>2}"));
        } else if self.err.is_some() {
            s.push_str("   ");
        }
        if let Some(e) = &self.err {
            s.push_str(&format!(" {e:>20}"));
        }
        for x in &self.extra {
            s.push(' ');
            s.push_str(x);
        }
        s
    }

    /// The value as a float (Fortran `D` exponents are accepted).
    pub fn as_f64(&self) -> Option<f64> {
        fortran_f64(&self.value)
    }

    /// The value as an MJD, at full precision.
    pub fn as_mjd(&self) -> Option<Mjd> {
        Mjd::parse(&self.value).ok()
    }

    /// The value as `[-]hh:mm:ss.s` or `dd:mm:ss.s`, in hours or degrees.
    pub fn as_sexagesimal(&self) -> Option<f64> {
        parse_sexagesimal(&self.value)
    }

    /// The fit flag, if there is one.
    pub fn fit_flag(&self) -> Option<u8> {
        self.fit.as_deref()?.parse().ok()
    }

    /// Whether the parameter is fitted (a non-zero fit flag).
    pub fn is_fitted(&self) -> bool {
        self.fit_flag().is_some_and(|f| f != 0)
    }

    /// The uncertainty as a float.
    pub fn err_f64(&self) -> Option<f64> {
        fortran_f64(self.err.as_deref()?)
    }
}

/// A par file.
#[derive(Debug, Clone, PartialEq)]
pub struct ParFile {
    /// The lines, in order.
    pub lines: Vec<ParLine>,
    /// Line endings.
    pub style: LineStyle,
}

impl Default for ParFile {
    fn default() -> Self {
        ParFile {
            lines: Vec::new(),
            style: LineStyle::unix(),
        }
    }
}

impl ParFile {
    /// Parse a par file.
    pub fn parse(text: &str) -> Result<Self> {
        let (raw, style) = split_lines(text);
        let lines = raw
            .into_iter()
            .map(|l| {
                let t = l.trim_start();
                if t.is_empty() {
                    ParLine::Blank(l.to_string())
                } else if t.starts_with('#') || l == "C" || l.starts_with("C ") {
                    ParLine::Comment(l.to_string())
                } else {
                    ParLine::Param(Param::parse(l).expect("line is not blank"))
                }
            })
            .collect();
        Ok(ParFile { lines, style })
    }

    /// Parse a par file from bytes.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        Self::parse(&utf8(buf, "par file")?)
    }

    /// Read a par file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&fs::read(path)?)
    }

    /// Format the file.
    pub fn to_text(&self) -> String {
        let lines: Vec<String> = self
            .lines
            .iter()
            .map(|l| match l {
                ParLine::Param(p) => p.to_line(),
                ParLine::Comment(s) | ParLine::Blank(s) => s.clone(),
            })
            .collect();
        join_lines(&lines, self.style)
    }

    /// Encode the file.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.to_text().into_bytes()
    }

    /// Write the file.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_file(path.as_ref(), &self.to_bytes())
    }

    /// Every parameter, in order.
    pub fn params(&self) -> impl Iterator<Item = &Param> {
        self.lines.iter().filter_map(|l| match l {
            ParLine::Param(p) => Some(p),
            _ => None,
        })
    }

    /// The first parameter with this name (case-insensitive; `RA`/`RAJ`,
    /// `E`/`ECC`, `ELONG`/`LAMBDA` and similar aliases match each other).
    pub fn get(&self, name: &str) -> Option<&Param> {
        self.params().find(|p| same_name(&p.name, name))
    }

    /// Mutable access to the first parameter with this name.
    pub fn get_mut(&mut self, name: &str) -> Option<&mut Param> {
        self.lines.iter_mut().find_map(|l| match l {
            ParLine::Param(p) if same_name(&p.name, name) => Some(p),
            _ => None,
        })
    }

    /// Every parameter with this name, such as all the `JUMP`s.
    pub fn get_all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Param> + 'a {
        self.params().filter(move |p| same_name(&p.name, name))
    }

    /// Set the value of a parameter, adding it at the end if absent.
    pub fn set(&mut self, name: &str, value: impl Into<String>) {
        let value = value.into();
        match self.get_mut(name) {
            Some(p) => p.value = value,
            None => self.lines.push(ParLine::Param(Param::new(name, value))),
        }
    }

    /// Remove every parameter with this name. Returns how many were removed.
    pub fn remove(&mut self, name: &str) -> usize {
        let before = self.lines.len();
        self.lines
            .retain(|l| !matches!(l, ParLine::Param(p) if same_name(&p.name, name)));
        before - self.lines.len()
    }

    /// A parameter's value as a float.
    pub fn f64(&self, name: &str) -> Option<f64> {
        self.get(name)?.as_f64()
    }

    /// A parameter's value as an MJD, at full precision.
    pub fn mjd(&self, name: &str) -> Option<Mjd> {
        self.get(name)?.as_mjd()
    }

    /// A parameter's value as text.
    pub fn str(&self, name: &str) -> Option<&str> {
        Some(self.get(name)?.value.as_str())
    }

    /// Right ascension (`RAJ`/`RA`) in radians.
    pub fn ra_rad(&self) -> Option<f64> {
        Some((self.get("RAJ")?.as_sexagesimal()? * 15.0).to_radians())
    }

    /// Declination (`DECJ`/`DEC`) in radians.
    pub fn dec_rad(&self) -> Option<f64> {
        Some(self.get("DECJ")?.as_sexagesimal()?.to_radians())
    }
}

impl std::str::FromStr for ParFile {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenises() {
        let p = Param::parse("F1     -1.728577457548D-15  1  2.410012118551D-20").unwrap();
        assert_eq!(p.value, "-1.728577457548D-15");
        assert_eq!(p.fit_flag(), Some(1));
        assert_eq!(p.as_f64(), Some(-1.728577457548e-15));
        assert_eq!(p.err_f64(), Some(2.410012118551e-20));

        let p = Param::parse("JUMP -fe L-wide -0.000006 1 0.000001").unwrap();
        assert_eq!(p.selector, ["-fe", "L-wide"]);
        assert_eq!(p.value, "-0.000006");
        assert!(p.is_fitted());

        let p = Param::parse("JUMP MJD 50000 51000 0 1").unwrap();
        assert_eq!(p.selector, ["MJD", "50000", "51000"]);
        assert_eq!((p.value.as_str(), p.fit.as_deref()), ("0", Some("1")));

        let p = Param::parse("T2EFAC -f L-wide 1.1").unwrap();
        assert_eq!((p.value.as_str(), p.err.as_deref()), ("1.1", None));

        let p = Param::parse("PX 6.8935 0.3684").unwrap();
        assert_eq!((p.fit.as_deref(), p.err.as_deref()), (None, Some("0.3684")));
        let p = Param::parse("TZRSITE  ao").unwrap();
        assert_eq!(p.value, "ao");
    }

    #[test]
    fn edits() {
        let mut par =
            ParFile::parse("PSR J0000+0000\nF0 1.0 1 0.1\nJUMP -f a 1\nJUMP -f b 2\n").unwrap();
        assert_eq!(par.get_all("jump").count(), 2);
        par.set("F0", "2.5");
        par.set("DM", "10");
        assert_eq!(par.f64("F0"), Some(2.5));
        let text = par.to_text();
        assert!(text.contains("JUMP -f a 1\n"));
        let back = ParFile::parse(&text).unwrap();
        assert_eq!(back.get("F0").unwrap().err_f64(), Some(0.1));
        assert_eq!(back.str("DM"), Some("10"));
        assert_eq!(par.remove("JUMP"), 2);
        assert_eq!(
            parse_sexagesimal("-47:15:08.2315245").unwrap().signum(),
            -1.0
        );
    }
}
