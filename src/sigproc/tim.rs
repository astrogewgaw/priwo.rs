use std::fs;
use std::path::Path;

use super::{SigprocHeader, check_dtype, decode, encode};
use crate::array::DynArray1;
use crate::error::{Error, Result};
use crate::io::write_file;

/// A SIGPROC time series (`.tim`) file.
///
/// `data` keeps the on-disk element type, as for
/// [`Filterbank`](super::Filterbank).
#[derive(Debug, Clone, PartialEq)]
pub struct TimeSeries {
    /// The header.
    pub header: SigprocHeader,
    /// The samples.
    pub data: DynArray1,
}

impl TimeSeries {
    /// Parse a whole time series file held in memory.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        let (header, at) = SigprocHeader::parse(buf)?;
        let data = decode(&buf[at..], &header)?;
        Ok(TimeSeries { header, data })
    }

    /// Read a time series file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&fs::read(path)?)
    }

    /// Encode the file, after checking that the data agree with the header.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let h = &self.header;
        check_dtype(h, self.data.dtype())?;
        if self.data.is_empty() {
            return Err(Error::Shape("no samples to write".into()));
        }
        let mut out = h.to_bytes()?;
        let nbits = h.nbits.unwrap_or_default() as u32;
        let e = h.endian;
        match &self.data {
            DynArray1::U8(a) => encode(a.iter(), nbits, e, &mut out)?,
            DynArray1::I8(a) => encode(a.iter(), nbits, e, &mut out)?,
            DynArray1::U16(a) => encode(a.iter(), nbits, e, &mut out)?,
            DynArray1::I16(a) => encode(a.iter(), nbits, e, &mut out)?,
            DynArray1::F32(a) => encode(a.iter(), nbits, e, &mut out)?,
            DynArray1::F64(a) => encode(a.iter(), nbits, e, &mut out)?,
        }
        Ok(out)
    }

    /// Write the file. Nothing is written if the data are invalid.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_file(path.as_ref(), &self.to_bytes()?)
    }

    /// Number of samples.
    pub fn nsamples(&self) -> usize {
        self.data.len()
    }
}
