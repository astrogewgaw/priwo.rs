use std::fs;
use std::path::Path;

use ndarray::{Array2, ShapeBuilder};

use super::{SigprocHeader, check_dtype, decode, encode};
use crate::array::{DynArray1, DynArray2};
use crate::error::{Error, Result};
use crate::io::write_file;

/// A SIGPROC filterbank (`.fil`) file.
///
/// `data` has shape `(nchans, nsamples)` and keeps the on-disk element type:
/// 1-, 2- and 4-bit samples are unpacked to `u8`; 8- and 16-bit samples are
/// signed or unsigned according to the `signed` keyword; 32- and 64-bit
/// samples are floats.
#[derive(Debug, Clone, PartialEq)]
pub struct Filterbank {
    /// The header.
    pub header: SigprocHeader,
    /// The data, with shape `(nchans, nsamples)`.
    pub data: DynArray2,
}

fn nchans(h: &SigprocHeader) -> Result<usize> {
    let n = h.nchans.ok_or_else(|| Error::Missing("nchans".into()))?;
    if n <= 0 {
        return Err(Error::value("nchans", format!("{n} is not positive")));
    }
    if h.nifs.unwrap_or(1) != 1 {
        return Err(Error::Unsupported(format!(
            "filterbanks with nifs = {}",
            h.nifs.unwrap_or(1)
        )));
    }
    Ok(n as usize)
}

impl Filterbank {
    /// Parse a whole filterbank file held in memory.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        let (header, at) = SigprocHeader::parse(buf)?;
        let nf = nchans(&header)?;
        let flat = decode(&buf[at..], &header)?;
        if flat.len() % nf != 0 {
            return Err(Error::Truncated(format!(
                "filterbank data: {} samples is not a whole number of {nf}-channel spectra",
                flat.len()
            )));
        }
        let nt = flat.len() / nf;
        // The file stores one spectrum after another: (nsamples, nchans) in
        // row-major order, which is (nchans, nsamples) in column-major order.
        macro_rules! shape {
            ($a:expr) => {
                Array2::from_shape_vec((nf, nt).f(), $a.into_raw_vec_and_offset().0)
                    .expect("length checked above")
            };
        }
        let data = match flat {
            DynArray1::U8(a) => DynArray2::U8(shape!(a)),
            DynArray1::I8(a) => DynArray2::I8(shape!(a)),
            DynArray1::U16(a) => DynArray2::U16(shape!(a)),
            DynArray1::I16(a) => DynArray2::I16(shape!(a)),
            DynArray1::F32(a) => DynArray2::F32(shape!(a)),
            DynArray1::F64(a) => DynArray2::F64(shape!(a)),
        };
        Ok(Filterbank { header, data })
    }

    /// Read a filterbank file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&fs::read(path)?)
    }

    /// Encode the file, after checking that the data agree with the header.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let h = &self.header;
        let nf = nchans(h)?;
        check_dtype(h, self.data.dtype())?;
        let (rows, cols) = self.data.dim();
        if rows != nf {
            return Err(Error::Shape(format!(
                "data have {rows} channels, but nchans = {nf}"
            )));
        }
        if cols == 0 {
            return Err(Error::Shape("no samples to write".into()));
        }
        let mut out = h.to_bytes()?;
        let nbits = h.nbits.unwrap_or_default() as u32;
        let e = h.endian;
        // Transposing gives (nsamples, nchans), whose logical order is file order.
        match &self.data {
            DynArray2::U8(a) => encode(a.t().iter(), nbits, e, &mut out)?,
            DynArray2::I8(a) => encode(a.t().iter(), nbits, e, &mut out)?,
            DynArray2::U16(a) => encode(a.t().iter(), nbits, e, &mut out)?,
            DynArray2::I16(a) => encode(a.t().iter(), nbits, e, &mut out)?,
            DynArray2::F32(a) => encode(a.t().iter(), nbits, e, &mut out)?,
            DynArray2::F64(a) => encode(a.t().iter(), nbits, e, &mut out)?,
        }
        Ok(out)
    }

    /// Write the file. Nothing is written if the data are invalid.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_file(path.as_ref(), &self.to_bytes()?)
    }

    /// Number of channels.
    pub fn nchans(&self) -> usize {
        self.data.dim().0
    }

    /// Number of time samples.
    pub fn nsamples(&self) -> usize {
        self.data.dim().1
    }
}
