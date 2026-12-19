//! TEMPO timing residuals (`resid2.tmp`).
//!
//! TEMPO writes one Fortran unformatted record per TOA (`src/fit.f`,
//! `src/glsfit.f`): a 4-byte length marker (72), nine `real*8` values
//! `ct, dt2, dt2sec, phase, frq, weight, terr, y, ddmch`, and the marker
//! again, in the machine's byte order. Files with 8-byte markers are also
//! read.

use std::fs;
use std::path::Path;

use ndarray::Array1;

use crate::error::{Error, Result};
use crate::io::{ByteReader, ByteWriter, Endian, write_file};

const NVALS: usize = 9;
const PAYLOAD: usize = NVALS * 8;

/// TEMPO residuals, one value per TOA in each column.
#[derive(Debug, Clone, PartialEq)]
pub struct Residuals {
    /// Barycentric TOAs (MJD).
    pub bary_toa: Array1<f64>,
    /// Post-fit residuals (turns).
    pub postfit_phase: Array1<f64>,
    /// Post-fit residuals (s).
    pub postfit_sec: Array1<f64>,
    /// Orbital phase (turns), where applicable.
    pub orbital_phase: Array1<f64>,
    /// Barycentric observing frequency (MHz).
    pub bary_freq: Array1<f64>,
    /// Weight in the fit.
    pub weight: Array1<f64>,
    /// TOA uncertainty (µs).
    pub uncertainty: Array1<f64>,
    /// Pre-fit residuals (turns).
    pub prefit_phase: Array1<f64>,
    /// DM correction (pc cm^-3).
    pub ddm: Array1<f64>,
    /// Byte order of the file.
    pub endian: Endian,
    /// Size of the record-length markers: 4 (TEMPO's default) or 8.
    pub marker_size: usize,
}

impl Residuals {
    fn columns(&self) -> [&Array1<f64>; NVALS] {
        [
            &self.bary_toa,
            &self.postfit_phase,
            &self.postfit_sec,
            &self.orbital_phase,
            &self.bary_freq,
            &self.weight,
            &self.uncertainty,
            &self.prefit_phase,
            &self.ddm,
        ]
    }

    /// Number of TOAs.
    pub fn ntoas(&self) -> usize {
        self.bary_toa.len()
    }

    /// Parse a residuals file held in memory.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        let (endian, marker_size) = [
            (Endian::Little, 4),
            (Endian::Big, 4),
            (Endian::Little, 8),
            (Endian::Big, 8),
        ]
        .into_iter()
        .find(|&(e, m)| {
            // Both markers of the first record must hold the payload size:
            // an 8-byte little-endian marker also reads as a 4-byte one.
            let mut r = ByteReader::new(buf, e);
            let lead = read_marker(&mut r, m);
            let _ = r.take(PAYLOAD, "");
            let trail = read_marker(&mut r, m);
            lead.ok() == Some(PAYLOAD as i64) && trail.ok() == Some(PAYLOAD as i64)
        })
        .ok_or(Error::BadMagic("TEMPO residuals"))?;
        let reclen = PAYLOAD + 2 * marker_size;
        if !buf.len().is_multiple_of(reclen) {
            return Err(Error::Truncated(format!(
                "residuals: {} bytes is not a whole number of {reclen}-byte records",
                buf.len()
            )));
        }
        let n = buf.len() / reclen;
        let mut cols: Vec<Vec<f64>> = (0..NVALS).map(|_| Vec::with_capacity(n)).collect();
        let mut r = ByteReader::new(buf, endian);
        for i in 0..n {
            let lead = read_marker(&mut r, marker_size)?;
            let vals = r.get_n::<f64>(NVALS, "residual record")?;
            let trail = read_marker(&mut r, marker_size)?;
            if lead != PAYLOAD as i64 || trail != PAYLOAD as i64 {
                return Err(Error::value(
                    "record marker",
                    format!("record {i} has markers {lead} and {trail}, expected {PAYLOAD}"),
                ));
            }
            for (c, v) in cols.iter_mut().zip(vals) {
                c.push(v);
            }
        }
        let mut it = cols.into_iter().map(Array1::from);
        let mut next = || it.next().expect("9 columns");
        Ok(Residuals {
            bary_toa: next(),
            postfit_phase: next(),
            postfit_sec: next(),
            orbital_phase: next(),
            bary_freq: next(),
            weight: next(),
            uncertainty: next(),
            prefit_phase: next(),
            ddm: next(),
            endian,
            marker_size,
        })
    }

    /// Read a residuals file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&fs::read(path)?)
    }

    /// Encode the file, after checking that every column has one value per
    /// TOA.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let n = self.ntoas();
        if self.columns().iter().any(|c| c.len() != n) {
            return Err(Error::Shape("residual columns differ in length".into()));
        }
        if self.marker_size != 4 && self.marker_size != 8 {
            return Err(Error::value("marker_size", "must be 4 or 8"));
        }
        let mut w = ByteWriter::new(self.endian);
        let cols = self.columns();
        for i in 0..n {
            self.put_marker(&mut w);
            for c in cols {
                w.put(c[i]);
            }
            self.put_marker(&mut w);
        }
        Ok(w.buf)
    }

    fn put_marker(&self, w: &mut ByteWriter) {
        if self.marker_size == 4 {
            w.put(PAYLOAD as i32);
        } else {
            w.put(PAYLOAD as i64);
        }
    }

    /// Write the file.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_file(path.as_ref(), &self.to_bytes()?)
    }

    /// Pre-fit residuals (s), which TEMPO does not store: the pre-fit phase
    /// residuals times the pulse period implied by the post-fit residuals.
    /// `None` if no TOA has a non-zero post-fit phase residual.
    pub fn prefit_sec(&self) -> Option<Array1<f64>> {
        let period = self
            .postfit_sec
            .iter()
            .zip(&self.postfit_phase)
            .find(|&(_, &p)| p != 0.0)
            .map(|(s, p)| s / p)?;
        Some(&self.prefit_phase * period)
    }

    /// TOA uncertainties in seconds.
    pub fn uncertainty_sec(&self) -> Array1<f64> {
        &self.uncertainty * 1e-6
    }
}

fn read_marker(r: &mut ByteReader<'_>, size: usize) -> Result<i64> {
    if size == 4 {
        r.get::<i32>("record marker").map(i64::from)
    } else {
        r.get::<i64>("record marker")
    }
}
