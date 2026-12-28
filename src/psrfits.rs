//! PSRFITS search-mode and fold-mode files.
//!
//! The file is kept as a [`FitsFile`], so every card and every HDU
//! (`HISTORY`, `PSRPARAM`, `POLYCO`, …) survives a round-trip byte for byte.
//! Typed accessors read the primary header and the `SUBINT` table; setters
//! replace the data in place.
//!
//! Reference: the PSRFITS definition
//! (<https://www.atnf.csiro.au/research/pulsar/psrfits_definition/Psrfits.html>)
//! and PRESTO's `src/psrfits.c`.

use std::fs;
use std::path::Path;

use ndarray::{Array1, Array2, Array4};

use crate::bits::{self, BitOrder};
use crate::error::{Error, Result};
use crate::fits::{FitsFile, Hdu, Header};
use crate::io::write_file;
use crate::mjd::Mjd;

/// Search-mode samples, with shape `(nsub, nsblk, npol, nchan)`.
#[derive(Debug, Clone, PartialEq)]
pub enum SearchData {
    /// 1-, 2-, 4- or 8-bit samples (unpacked to one per byte).
    U8(Array4<u8>),
    /// 16-bit samples.
    I16(Array4<i16>),
    /// 32-bit float samples.
    F32(Array4<f32>),
}

impl SearchData {
    /// The shape.
    pub fn dim(&self) -> (usize, usize, usize, usize) {
        match self {
            SearchData::U8(a) => a.dim(),
            SearchData::I16(a) => a.dim(),
            SearchData::F32(a) => a.dim(),
        }
    }
}

/// A PSRFITS file.
#[derive(Debug, Clone, PartialEq)]
pub struct PsrFits {
    /// The underlying FITS file.
    pub fits: FitsFile,
}

fn usize_key(h: &Header, key: &str) -> Result<usize> {
    let v = h.int(key).ok_or_else(|| Error::Missing(key.into()))?;
    usize::try_from(v).map_err(|_| Error::value(key, format!("{v} is negative")))
}

impl PsrFits {
    /// Wrap a FITS file, checking that it looks like PSRFITS.
    pub fn new(fits: FitsFile) -> Result<Self> {
        if fits.hdus.is_empty() {
            return Err(Error::BadMagic("PSRFITS"));
        }
        let p = PsrFits { fits };
        let psrfits = p.primary().str("FITSTYPE").as_deref() == Some("PSRFITS");
        if !psrfits && p.fits.hdu("SUBINT").is_none() {
            return Err(Error::BadMagic("PSRFITS"));
        }
        Ok(p)
    }

    /// Parse a PSRFITS file held in memory.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        Self::new(FitsFile::from_bytes(buf)?)
    }

    /// Read a PSRFITS file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&fs::read(path)?)
    }

    /// Encode the file.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.fits.to_bytes()
    }

    /// Write the file. Nothing is written if it is inconsistent.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_file(path.as_ref(), &self.to_bytes()?)
    }

    /// The primary header.
    pub fn primary(&self) -> &Header {
        &self.fits.hdus[0].header
    }

    /// `OBS_MODE`: `"SEARCH"`, `"PSR"` (fold mode) or `"CAL"`.
    pub fn obs_mode(&self) -> Option<String> {
        self.primary().str("OBS_MODE")
    }

    /// Whether this is search-mode data.
    pub fn is_search(&self) -> bool {
        matches!(self.obs_mode().as_deref(), Some("SEARCH" | "SRCH"))
    }

    /// The start time, from `STT_IMJD`, `STT_SMJD` and `STT_OFFS`.
    pub fn start_mjd(&self) -> Option<Mjd> {
        let h = self.primary();
        let day = h.int("STT_IMJD")?;
        let secs = h.float("STT_SMJD")? + h.float("STT_OFFS").unwrap_or(0.0);
        Some(Mjd::new(day, secs / 86400.0))
    }

    /// The `SUBINT` table.
    pub fn subint(&self) -> Result<&Hdu> {
        self.fits
            .hdu("SUBINT")
            .ok_or_else(|| Error::Missing("SUBINT HDU".into()))
    }

    fn subint_mut(&mut self) -> Result<&mut Hdu> {
        self.fits
            .hdu_mut("SUBINT")
            .ok_or_else(|| Error::Missing("SUBINT HDU".into()))
    }

    /// Number of sub-integrations (rows of `SUBINT`).
    pub fn nsub(&self) -> Result<usize> {
        Ok(self.subint()?.nrows())
    }

    /// Number of channels.
    pub fn nchan(&self) -> Result<usize> {
        usize_key(&self.subint()?.header, "NCHAN")
    }

    /// Number of polarisations.
    pub fn npol(&self) -> Result<usize> {
        usize_key(&self.subint()?.header, "NPOL")
    }

    /// Bins per profile (fold mode).
    pub fn nbin(&self) -> Result<usize> {
        usize_key(&self.subint()?.header, "NBIN")
    }

    /// Samples per sub-integration (search mode).
    pub fn nsblk(&self) -> Result<usize> {
        usize_key(&self.subint()?.header, "NSBLK")
    }

    /// Bits per sample.
    pub fn nbits(&self) -> Result<usize> {
        usize_key(&self.subint()?.header, "NBITS")
    }

    /// Sampling time (s).
    pub fn tbin(&self) -> Result<f64> {
        self.subint()?
            .header
            .float("TBIN")
            .ok_or_else(|| Error::Missing("TBIN".into()))
    }

    fn col1(&self, name: &str) -> Result<Array1<f64>> {
        Ok(Array1::from(self.subint()?.read_col_f64(name)?))
    }

    fn col2(&self, name: &str, width: usize) -> Result<Array2<f64>> {
        let v = self.subint()?.read_col_f64(name)?;
        let nsub = self.nsub()?;
        Array2::from_shape_vec((nsub, width), v)
            .map_err(|_| Error::Shape(format!("{name} does not have {width} values per row")))
    }

    /// `TSUBINT`: duration of each sub-integration (s).
    pub fn tsubint(&self) -> Result<Array1<f64>> {
        self.col1("TSUBINT")
    }

    /// `OFFS_SUB`: offset of each sub-integration's centre from the start (s).
    pub fn offs_sub(&self) -> Result<Array1<f64>> {
        self.col1("OFFS_SUB")
    }

    /// `DAT_FREQ`: channel frequencies (MHz), shape `(nsub, nchan)`.
    pub fn dat_freq(&self) -> Result<Array2<f64>> {
        self.col2("DAT_FREQ", self.nchan()?)
    }

    /// `DAT_WTS`: channel weights, shape `(nsub, nchan)`.
    pub fn dat_wts(&self) -> Result<Array2<f64>> {
        self.col2("DAT_WTS", self.nchan()?)
    }

    /// `DAT_OFFS`: data offsets, shape `(nsub, npol * nchan)`.
    pub fn dat_offs(&self) -> Result<Array2<f64>> {
        self.col2("DAT_OFFS", self.npol()? * self.nchan()?)
    }

    /// `DAT_SCL`: data scales, shape `(nsub, npol * nchan)`.
    pub fn dat_scl(&self) -> Result<Array2<f64>> {
        self.col2("DAT_SCL", self.npol()? * self.nchan()?)
    }

    fn search_shape(&self) -> Result<(usize, usize, usize, usize)> {
        Ok((self.nsub()?, self.nsblk()?, self.npol()?, self.nchan()?))
    }

    /// Search-mode samples, shape `(nsub, nsblk, npol, nchan)`. 1-, 2- and
    /// 4-bit samples are unpacked (the first sample is in the most
    /// significant bits, as PSRFITS requires).
    pub fn search_data(&self) -> Result<SearchData> {
        let shape = self.search_shape()?;
        let nbits = self.nbits()?;
        let h = self.subint()?;
        let bad = |_| Error::Shape("DATA does not match NSBLK, NPOL and NCHAN".into());
        Ok(match nbits {
            1 | 2 | 4 => {
                let packed: Vec<u8> = h.read_col::<u8>("DATA")?;
                let v = bits::unpack(&packed, nbits as u32, BitOrder::Big)?;
                SearchData::U8(Array4::from_shape_vec(shape, v).map_err(bad)?)
            }
            8 => SearchData::U8(
                Array4::from_shape_vec(shape, h.read_col::<u8>("DATA")?).map_err(bad)?,
            ),
            16 => SearchData::I16(
                Array4::from_shape_vec(shape, h.read_col::<i16>("DATA")?).map_err(bad)?,
            ),
            32 => SearchData::F32(
                Array4::from_shape_vec(shape, h.read_col::<f32>("DATA")?).map_err(bad)?,
            ),
            n => return Err(Error::Unsupported(format!("{n}-bit PSRFITS data"))),
        })
    }

    /// Replace the search-mode samples. The shape and type must match the
    /// file's.
    pub fn set_search_data(&mut self, data: &SearchData) -> Result<()> {
        let shape = self.search_shape()?;
        if data.dim() != shape {
            return Err(Error::Shape(format!(
                "data have shape {:?}, expected {shape:?}",
                data.dim()
            )));
        }
        let nbits = self.nbits()?;
        let h = self.subint_mut()?;
        match (nbits, data) {
            (1 | 2 | 4, SearchData::U8(a)) => {
                let v: Vec<u8> = a.iter().copied().collect();
                h.write_col_bytes("DATA", &bits::pack(&v, nbits as u32, BitOrder::Big)?)
            }
            (8, SearchData::U8(a)) => h.write_col("DATA", &a.iter().copied().collect::<Vec<_>>()),
            (16, SearchData::I16(a)) => h.write_col("DATA", &a.iter().copied().collect::<Vec<_>>()),
            (32, SearchData::F32(a)) => h.write_col("DATA", &a.iter().copied().collect::<Vec<_>>()),
            _ => Err(Error::DType {
                expected: format!("data for NBITS = {nbits}"),
                got: format!("{:?}", std::mem::discriminant(data)),
            }),
        }
    }

    fn fold_shape(&self) -> Result<(usize, usize, usize, usize)> {
        Ok((self.nsub()?, self.npol()?, self.nchan()?, self.nbin()?))
    }

    /// Fold-mode profiles as stored, shape `(nsub, npol, nchan, nbin)`.
    pub fn fold_data(&self) -> Result<Array4<i16>> {
        Array4::from_shape_vec(self.fold_shape()?, self.subint()?.read_col::<i16>("DATA")?)
            .map_err(|_| Error::Shape("DATA does not match NPOL, NCHAN and NBIN".into()))
    }

    /// Fold-mode profiles scaled to physical units:
    /// `data * DAT_SCL + DAT_OFFS`, shape `(nsub, npol, nchan, nbin)`.
    pub fn fold_scaled(&self) -> Result<Array4<f32>> {
        let data = self.fold_data()?;
        let (scl, offs) = (self.dat_scl()?, self.dat_offs()?);
        let nchan = self.nchan()?;
        let mut out = Array4::<f32>::zeros(data.dim());
        for ((s, p, c, b), v) in data.indexed_iter() {
            let k = p * nchan + c;
            out[[s, p, c, b]] = (f64::from(*v) * scl[[s, k]] + offs[[s, k]]) as f32;
        }
        Ok(out)
    }

    /// Replace the fold-mode profiles. The shape must match the file's.
    pub fn set_fold_data(&mut self, data: &Array4<i16>) -> Result<()> {
        let shape = self.fold_shape()?;
        if data.dim() != shape {
            return Err(Error::Shape(format!(
                "data have shape {:?}, expected {shape:?}",
                data.dim()
            )));
        }
        let v: Vec<i16> = data.iter().copied().collect();
        self.subint_mut()?.write_col("DATA", &v)
    }
}
