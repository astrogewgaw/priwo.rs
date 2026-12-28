//! PRESTO `.bestprof` files: the best profile from `prepfold`.
//!
//! The header is kept as text, entry by entry, so that every value keeps
//! exactly the digits PRESTO printed (`Prob(Noise) <  0   (~112.9 sigma)`,
//! `N/A`, `-0`, …). Typed accessors parse values on demand.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use ndarray::Array1;

use crate::cfmt;
use crate::error::{Error, Result};
use crate::io::write_file;
use crate::mjd::Mjd;

const RULE: &str = "######################################################";
/// Width of the key column, after `"# "`.
const KEY_WIDTH: usize = 17;

/// One `# key = value` header line.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    /// The key, e.g. `"P_topo (ms)"`.
    pub key: String,
    /// `'='`, or `'<'` for an upper limit (`Prob(Noise)`).
    pub sep: char,
    /// The value exactly as written, e.g. `"5.85347537656615  +/- 5.16e-08"`.
    pub value: String,
}

/// A PRESTO `.bestprof` file.
#[derive(Debug, Clone, PartialEq)]
pub struct Bestprof {
    /// The header entries, in order.
    pub header: Vec<Entry>,
    /// The profile, one value per bin.
    pub profile: Array1<f64>,
    /// Whether lines end in `\r\n` rather than `\n`. Set when reading a
    /// file that uses them.
    pub crlf: bool,
}

fn first_number(s: &str) -> Option<f64> {
    s.split_whitespace().next()?.parse().ok()
}

impl Bestprof {
    /// Parse a `.bestprof` file.
    pub fn parse(text: &str) -> Result<Self> {
        let crlf = text.contains("\r\n");
        let text = &text.replace("\r\n", "\n");
        let mut header = Vec::new();
        let mut lines = text.lines().enumerate();
        let mut ruled = false;
        for (i, line) in lines.by_ref() {
            if line.starts_with("##") {
                ruled = true;
                break;
            }
            let body = line
                .strip_prefix("# ")
                .ok_or_else(|| Error::parse(i + 1, "expected a `# key = value` line"))?;
            let fixed = body.as_bytes().get(KEY_WIDTH).copied();
            let (key, sep, value) = match fixed {
                Some(c @ (b'=' | b'<')) => (
                    &body[..KEY_WIDTH],
                    c as char,
                    body.get(KEY_WIDTH + 1..).unwrap_or(""),
                ),
                _ => {
                    let at = body
                        .find(['=', '<'])
                        .ok_or_else(|| Error::parse(i + 1, "no `=` or `<`"))?;
                    (&body[..at], body.as_bytes()[at] as char, &body[at + 1..])
                }
            };
            header.push(Entry {
                key: key.trim().to_string(),
                sep,
                value: value
                    .strip_prefix("  ")
                    .unwrap_or(value.trim_start())
                    .to_string(),
            });
        }
        if !ruled {
            return Err(Error::Missing("profile".into()));
        }
        let mut profile = Vec::new();
        for (i, line) in lines {
            if line.trim().is_empty() {
                continue;
            }
            let mut it = line.split_whitespace();
            let (Some(bin), Some(val), None) = (it.next(), it.next(), it.next()) else {
                return Err(Error::parse(i + 1, "expected `bin value`"));
            };
            if bin.parse::<usize>().ok() != Some(profile.len()) {
                return Err(Error::parse(
                    i + 1,
                    format!("expected bin {}, found `{bin}`", profile.len()),
                ));
            }
            profile.push(
                val.parse::<f64>()
                    .map_err(|_| Error::parse(i + 1, format!("`{val}` is not a number")))?,
            );
        }
        let b = Bestprof {
            header,
            profile: Array1::from(profile),
            crlf,
        };
        if let Some(n) = b.get("Profile Bins")
            && first_number(n) != Some(b.nbins() as f64)
        {
            return Err(Error::Shape(format!(
                "the profile has {} bins, but the header says {n}",
                b.nbins()
            )));
        }
        Ok(b)
    }

    /// Parse a `.bestprof` file from bytes.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        Self::parse(
            std::str::from_utf8(buf).map_err(|_| Error::value("bestprof", "not valid UTF-8"))?,
        )
    }

    /// Read a `.bestprof` file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::parse(&fs::read_to_string(path)?)
    }

    /// Format the file as `prepfold` does. The caller must keep the
    /// `Profile Bins` entry equal to the length of `profile`: this does not
    /// check it, but [`parse`](Self::parse) does.
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        for e in &self.header {
            let _ = writeln!(s, "# {:<KEY_WIDTH$}{}  {}", e.key, e.sep, e.value);
        }
        let _ = writeln!(s, "{RULE}");
        for (i, v) in self.profile.iter().enumerate() {
            let _ = writeln!(s, "{i:4}  {}", cfmt::g(*v, 7));
        }
        if self.crlf {
            s.replace('\n', "\r\n")
        } else {
            s
        }
    }

    /// Encode the file.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.to_text().into_bytes()
    }

    /// Write the file.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_file(path.as_ref(), &self.to_bytes())
    }

    /// The raw value of a header entry, trimmed.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.header
            .iter()
            .find(|e| e.key == key)
            .map(|e| e.value.trim())
    }

    /// The leading number of a header entry; `None` if absent or `N/A`.
    pub fn number(&self, key: &str) -> Option<f64> {
        first_number(self.get(key)?)
    }

    /// A `value +/- error` entry; `None` if absent or `N/A`.
    pub fn with_error(&self, key: &str) -> Option<(f64, f64)> {
        let (v, e) = self.get(key)?.split_once("+/-")?;
        Some((v.trim().parse().ok()?, e.trim().parse().ok()?))
    }

    /// The topocentric epoch, at full precision.
    pub fn epoch_topo(&self) -> Option<Mjd> {
        Mjd::parse(self.get("Epoch_topo")?).ok()
    }

    /// The barycentric epoch, at full precision.
    pub fn epoch_bary(&self) -> Option<Mjd> {
        Mjd::parse(self.get("Epoch_bary")?).ok()
    }

    /// The number of profile bins.
    pub fn nbins(&self) -> usize {
        self.profile.len()
    }
}
