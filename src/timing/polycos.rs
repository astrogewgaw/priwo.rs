//! TEMPO polynomial ephemerides (`polyco.dat`, `.polycos`).
//!
//! Each block is two header lines followed by the coefficients, three per
//! line. A block that is read and not changed is written back exactly.

use std::fs;
use std::path::Path;

use crate::cfmt;
use crate::error::{Error, Result};
use crate::io::write_file;
use crate::mjd::Mjd;
use crate::text::{LineStyle, fortran_f64, is_token, join_lines, split_lines, utf8};

/// One polyco block, valid for `span` minutes around `tmid`.
#[derive(Debug, Clone)]
pub struct Polyco {
    /// Pulsar name.
    pub psr: String,
    /// Date, `dd-MMM-yy`.
    pub date: String,
    /// UTC time, `hhmmss.ss`.
    pub utc: String,
    /// Reference epoch (MJD).
    pub tmid: Mjd,
    /// Dispersion measure (pc cm^-3).
    pub dm: f64,
    /// Doppler shift due to the Earth's motion (the file stores 1e4 times
    /// this).
    pub doppler: Option<f64>,
    /// log10 of the fit's rms residual (periods).
    pub log10rms: Option<f64>,
    /// Integer part of the reference phase.
    pub rphase_int: i64,
    /// Fractional part of the reference phase.
    pub rphase_frac: f64,
    /// Reference rotation frequency (Hz).
    pub f0: f64,
    /// Observatory code.
    pub site: String,
    /// Span of validity (minutes).
    pub span: u32,
    /// Observing frequency (MHz).
    pub freq: f64,
    /// Binary phase, for binary pulsars.
    pub binary_phase: Option<f64>,
    /// Binary frequency (1/day), for binary pulsars.
    pub binary_freq: Option<f64>,
    /// The coefficients.
    pub coeffs: Vec<f64>,
    raw: Option<Vec<String>>,
}

/// Compares the values; the original text of the block is not compared.
impl PartialEq for Polyco {
    fn eq(&self, o: &Self) -> bool {
        self.psr == o.psr
            && self.date == o.date
            && self.utc == o.utc
            && self.tmid == o.tmid
            && self.dm == o.dm
            && self.doppler == o.doppler
            && self.log10rms == o.log10rms
            && self.rphase_int == o.rphase_int
            && self.rphase_frac == o.rphase_frac
            && self.f0 == o.f0
            && self.site == o.site
            && self.span == o.span
            && self.freq == o.freq
            && self.binary_phase == o.binary_phase
            && self.binary_freq == o.binary_freq
            && self.coeffs == o.coeffs
    }
}

fn f(s: &str, what: &str, no: usize) -> Result<f64> {
    fortran_f64(s).ok_or_else(|| Error::parse(no, format!("cannot parse {what} `{s}`")))
}

impl Polyco {
    /// Parse one block from its lines. `no` is the first line's number.
    fn parse(lines: &[&str], no: usize) -> Result<(Self, usize)> {
        let l1 = lines[0];
        let mut t1: Vec<&str> = l1.split_whitespace().collect();
        if t1.len() == 6 {
            // Doppler and log10(rms) can run together: "0.605-10.064".
            let last = t1.pop().expect("6 tokens");
            match last.rfind('-').filter(|&i| i > 0) {
                Some(i) => {
                    t1.push(&last[..i]);
                    t1.push(&last[i..]);
                }
                None => t1.push(last),
            }
        }
        if t1.len() < 5 {
            return Err(Error::parse(
                no,
                "a polyco header line needs at least 5 fields",
            ));
        }
        let l2 = lines
            .get(1)
            .ok_or_else(|| Error::Truncated("polyco block".into()))?;
        let t2: Vec<&str> = l2.split_whitespace().collect();
        if t2.len() < 6 {
            return Err(Error::parse(
                no + 1,
                "a polyco header line needs at least 6 fields",
            ));
        }
        let ncoeff: usize = t2[4]
            .parse()
            .map_err(|_| Error::parse(no + 1, format!("cannot parse ncoeff `{}`", t2[4])))?;
        let nlines = ncoeff.div_ceil(3);
        let body = lines
            .get(2..2 + nlines)
            .ok_or_else(|| Error::Truncated("polyco coefficients".into()))?;
        let mut coeffs = Vec::with_capacity(ncoeff);
        for (i, l) in body.iter().enumerate() {
            for c in l.split_whitespace() {
                coeffs.push(f(c, "coefficient", no + 2 + i)?);
            }
        }
        if coeffs.len() != ncoeff {
            return Err(Error::parse(
                no + 2,
                format!("expected {ncoeff} coefficients, found {}", coeffs.len()),
            ));
        }
        let rphase = Mjd::parse(t2[0])
            .map_err(|_| Error::parse(no + 1, format!("cannot parse phase `{}`", t2[0])))?;
        let opt = |t: Option<&&str>, what: &str, n: usize| -> Result<Option<f64>> {
            t.map(|s| f(s, what, n)).transpose()
        };
        let used = 2 + nlines;
        Ok((
            Polyco {
                psr: t1[0].to_string(),
                date: t1[1].to_string(),
                utc: t1[2].to_string(),
                tmid: Mjd::parse(t1[3])
                    .map_err(|_| Error::parse(no, format!("cannot parse TMID `{}`", t1[3])))?,
                dm: f(t1[4], "DM", no)?,
                doppler: opt(t1.get(5), "doppler", no)?.map(|d| d * 1e-4),
                log10rms: opt(t1.get(6), "log10(rms)", no)?,
                rphase_int: rphase.day,
                rphase_frac: rphase.frac,
                f0: f(t2[1], "F0", no + 1)?,
                site: t2[2].to_string(),
                span: t2[3]
                    .parse()
                    .map_err(|_| Error::parse(no + 1, format!("cannot parse span `{}`", t2[3])))?,
                freq: f(t2[5], "frequency", no + 1)?,
                binary_phase: opt(t2.get(6), "binary phase", no + 1)?,
                binary_freq: opt(t2.get(7), "binary frequency", no + 1)?,
                coeffs,
                raw: Some(lines[..used].iter().map(|s| s.to_string()).collect()),
            },
            used,
        ))
    }

    /// Format the block in TEMPO's layout.
    fn to_lines(&self) -> Result<Vec<String>> {
        if let Some(raw) = &self.raw {
            let refs: Vec<&str> = raw.iter().map(String::as_str).collect();
            if Polyco::parse(&refs, 1).ok().map(|(p, _)| p).as_ref() == Some(self) {
                return Ok(raw.clone());
            }
        }
        if self.coeffs.is_empty() {
            return Err(Error::value("coeffs", "a polyco block needs coefficients"));
        }
        self.tmid.check("tmid")?;
        let rphase = Mjd {
            day: self.rphase_int,
            frac: self.rphase_frac,
        };
        rphase.check("rphase_frac")?;
        for (text, what) in [
            (&self.psr, "psr"),
            (&self.date, "date"),
            (&self.utc, "utc"),
            (&self.site, "site"),
        ] {
            if !is_token(text) {
                return Err(Error::value(what, "is empty or has a space"));
            }
        }
        // The site follows the frequency, and needs a space before it.
        if self.site.len() > 4 {
            return Err(Error::value("site", "is wider than 4 columns"));
        }
        let mut l1 = format!(
            "{:<10}{:>10}{:>11}{:>20}{:21.6}",
            self.psr,
            self.date,
            self.utc,
            self.tmid.format(11),
            self.dm
        );
        if let Some(d) = self.doppler {
            l1.push_str(&format!("{:7.3}", d * 1e4));
            if let Some(r) = self.log10rms {
                l1.push_str(&format!("{r:7.3}"));
            }
        }
        let mut l2 = format!(
            "{:>20}{:18.12}{:>5}{:5}{:5}{:15.3}",
            rphase.format(6),
            self.f0,
            self.site,
            self.span,
            self.coeffs.len(),
            self.freq
        );
        if let Some(p) = self.binary_phase {
            l2.push_str(&format!("{:>10}", p.to_string()));
            if let Some(fb) = self.binary_freq {
                l2.push_str(&format!(" {fb}"));
            }
        }
        let mut out = vec![l1, format!("{l2:<79}")];
        for row in self.coeffs.chunks(3) {
            out.push(
                row.iter()
                    .map(|c| format!("{:>25}", cfmt::e(*c, 16).to_uppercase()))
                    .collect(),
            );
        }
        Ok(out)
    }

    /// Minutes from `tmid` to `t`.
    fn dt_min(&self, t: Mjd) -> f64 {
        ((t.day - self.tmid.day) as f64 + (t.frac - self.tmid.frac)) * 1440.0
    }

    /// Whether `t` lies within the block's span.
    pub fn covers(&self, t: Mjd) -> bool {
        self.dt_min(t).abs() <= self.span as f64 / 2.0
    }

    /// The pulse phase at `t`, as (integer turns, fraction in `[0, 1)`).
    pub fn phase(&self, t: Mjd) -> (i64, f64) {
        let dt = self.dt_min(t);
        let poly: f64 = self.coeffs.iter().rev().fold(0.0, |acc, c| acc * dt + c);
        let spin = dt * 60.0 * self.f0;
        let (si, sf) = (spin.floor(), spin - spin.floor());
        let frac = self.rphase_frac + sf + poly;
        let carry = frac.floor();
        (self.rphase_int + si as i64 + carry as i64, frac - carry)
    }

    /// The apparent spin frequency (Hz) at `t`.
    pub fn frequency(&self, t: Mjd) -> f64 {
        let dt = self.dt_min(t);
        let deriv: f64 = self
            .coeffs
            .iter()
            .enumerate()
            .skip(1)
            .rev()
            .fold(0.0, |acc, (i, c)| acc * dt + i as f64 * c);
        self.f0 + deriv / 60.0
    }
}

/// A polyco file: a sequence of [`Polyco`] blocks.
#[derive(Debug, Clone, PartialEq)]
pub struct Polycos {
    /// The blocks, in order.
    pub blocks: Vec<Polyco>,
    /// Line endings.
    pub style: LineStyle,
}

impl Polycos {
    /// Parse a polyco file. Blank lines between blocks are skipped, and are
    /// not written back.
    pub fn parse(text: &str) -> Result<Self> {
        let (lines, style) = split_lines(text);
        let mut blocks = Vec::new();
        let mut i = 0;
        while i < lines.len() {
            if lines[i].trim().is_empty() {
                i += 1;
                continue;
            }
            let (p, used) = Polyco::parse(&lines[i..], i + 1)?;
            blocks.push(p);
            i += used;
        }
        Ok(Polycos { blocks, style })
    }

    /// Parse a polyco file from bytes.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        Self::parse(&utf8(buf, "polyco file")?)
    }

    /// Read a polyco file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&fs::read(path)?)
    }

    /// Format the file.
    pub fn to_text(&self) -> Result<String> {
        let mut lines = Vec::new();
        for b in &self.blocks {
            lines.extend(b.to_lines()?);
        }
        Ok(join_lines(&lines, self.style))
    }

    /// Encode the file.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.to_text()?.into_bytes())
    }

    /// Write the file.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_file(path.as_ref(), &self.to_bytes()?)
    }

    /// The block that covers `t` and whose `tmid` is closest to it.
    pub fn find(&self, t: Mjd) -> Option<&Polyco> {
        self.blocks
            .iter()
            .filter(|b| b.covers(t))
            .min_by(|a, b| a.dt_min(t).abs().total_cmp(&b.dt_min(t).abs()))
    }
}
