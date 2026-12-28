//! Modified Julian Dates with sub-nanosecond precision.

use std::fmt;
use std::str::FromStr;

use crate::error::{Error, Result};

/// A Modified Julian Date, split into an integer day and a fraction of a day.
///
/// An MJD near 60000 held in one `f64` resolves only about 1 µs. Splitting
/// it keeps about 0.01 ns, which is what TOAs, epochs and polycos need.
///
/// `frac` is always in `[0, 1)`.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct Mjd {
    /// The integer day.
    pub day: i64,
    /// The fraction of the day, in `[0, 1)`.
    pub frac: f64,
}

impl Mjd {
    /// Build an MJD from a day and a fraction, normalising the fraction into
    /// `[0, 1)`.
    pub fn new(day: i64, frac: f64) -> Self {
        let whole = frac.floor();
        let mut m = Mjd {
            day: day + whole as i64,
            frac: frac - whole,
        };
        if m.frac >= 1.0 {
            m.day += 1;
            m.frac = 0.0;
        }
        m
    }

    /// Build an MJD from one `f64` (which already limits its precision).
    pub fn from_f64(mjd: f64) -> Self {
        Mjd::new(0, mjd)
    }

    /// The MJD as one `f64`, losing precision beyond about 1 µs.
    pub fn as_f64(&self) -> f64 {
        self.day as f64 + self.frac
    }

    /// An error if the fraction, which anyone can set, is not in `[0, 1)`.
    pub(crate) fn check(&self, what: &str) -> Result<()> {
        if (0.0..1.0).contains(&self.frac) {
            Ok(())
        } else {
            Err(Error::value(
                what,
                format!("the fraction {} is not in [0, 1)", self.frac),
            ))
        }
    }

    /// Format with exactly `decimals` digits after the decimal point,
    /// rounding the fraction (and carrying into the day if needed).
    pub fn format(&self, decimals: usize) -> String {
        let m = Mjd::new(self.day, self.frac);
        let f = format!("{:.*}", decimals, m.frac);
        let (day, f) = if f.starts_with('1') {
            (m.day + 1, format!("{:.*}", decimals, 0.0))
        } else {
            (m.day, f)
        };
        // `f` is "0" or "0.ddd": drop the leading zero.
        format!("{}{}", day, &f[1..])
    }

    /// Parse an MJD written in decimal, keeping every digit of the fraction
    /// that an `f64` can hold. Fortran `D` exponents are accepted.
    pub fn parse(s: &str) -> Result<Self> {
        let t = s.trim();
        let bad = || Error::value("MJD", format!("cannot parse `{s}`"));
        if t.is_empty() {
            return Err(bad());
        }
        if t.contains(['e', 'E', 'd', 'D']) {
            let v: f64 = t.replace(['d', 'D'], "e").parse().map_err(|_| bad())?;
            return Ok(Mjd::from_f64(v));
        }
        let (neg, body) = match t.as_bytes()[0] {
            b'-' => (true, &t[1..]),
            b'+' => (false, &t[1..]),
            _ => (false, t),
        };
        let (ip, fp) = body.split_once('.').unwrap_or((body, ""));
        if (ip.is_empty() && fp.is_empty())
            || !ip.bytes().all(|b| b.is_ascii_digit())
            || !fp.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(bad());
        }
        let day: i64 = if ip.is_empty() {
            0
        } else {
            ip.parse().map_err(|_| bad())?
        };
        let frac: f64 = if fp.is_empty() {
            0.0
        } else {
            format!("0.{fp}").parse().map_err(|_| bad())?
        };
        Ok(if neg {
            Mjd::new(-day, -frac)
        } else {
            Mjd::new(day, frac)
        })
    }
}

impl FromStr for Mjd {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Mjd::parse(s)
    }
}

/// Prints the shortest decimal that parses back to the same `Mjd`.
impl fmt::Display for Mjd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.frac == 0.0 {
            write!(f, "{}.0", self.day)
        } else {
            let s = self.frac.to_string();
            write!(f, "{}{}", self.day, &s[1..])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_precision() {
        let m = Mjd::parse("50025.82216446328543").unwrap();
        assert_eq!(m.day, 50025);
        assert_eq!(m.format(14), "50025.82216446328543");
        assert_eq!(m.to_string(), "50025.82216446328543");
        let m = Mjd::parse("53393.561383615118386").unwrap();
        assert_eq!(m.format(15), "53393.561383615118386");
    }

    #[test]
    fn formats_and_carries() {
        let m = Mjd::parse("59000").unwrap();
        assert_eq!(m.format(3), "59000.000");
        assert_eq!(m.to_string(), "59000.0");
        assert_eq!(Mjd::new(10, 0.99999999).format(3), "11.000");
        assert_eq!(Mjd::new(10, 0.5).format(0), "10");
        assert_eq!(Mjd::parse("5.0D4").unwrap().day, 50000);
        assert_eq!(Mjd::parse("-1.25").unwrap(), Mjd::new(-2, 0.75));
        assert!(Mjd::parse("abc").is_err());
        assert!(Mjd::parse("1.2.3").is_err());
    }
}
