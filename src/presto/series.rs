//! PRESTO time series (`.dat`) and spectra (`.fft`).
//!
//! Both are raw little-endian arrays with the metadata in an `.inf` file of
//! the same name.

use std::fs;
use std::path::{Path, PathBuf};

use ndarray::Array1;
use num_complex::Complex32;

use super::Inf;
use crate::error::{Error, Result};
use crate::io::{Endian, decode_all, encode_all, write_files};

fn inf_path(path: &Path) -> PathBuf {
    path.with_extension("inf")
}

/// Write `inf` and `data`, or neither if one of them cannot be written.
fn write_pair(path: &Path, inf: &Inf, data: &[u8]) -> Result<()> {
    let text = inf.to_bytes()?;
    write_files(&[(&inf_path(path), &text), (path, data)])
}

/// A PRESTO time series: a `.dat` file and its `.inf` file.
#[derive(Debug, Clone, PartialEq)]
pub struct Dat {
    /// The metadata, from the `.inf` file.
    pub inf: Inf,
    /// The samples.
    pub data: Array1<f32>,
}

impl Dat {
    /// Read `path` (a `.dat` file) and the `.inf` file next to it.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let inf = Inf::read(inf_path(path))?;
        Self::from_bytes(inf, &fs::read(path)?)
    }

    /// Decode `.dat` data described by `inf`.
    pub fn from_bytes(inf: Inf, buf: &[u8]) -> Result<Self> {
        let data = Array1::from(decode_all::<f32>(buf, Endian::Little, ".dat data")?);
        if data.len() as u64 != inf.nsamples {
            return Err(Error::Shape(format!(
                ".dat file has {} samples, but the .inf file says {}",
                data.len(),
                inf.nsamples
            )));
        }
        Ok(Dat { inf, data })
    }

    /// Encode the samples.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if self.data.len() as u64 != self.inf.nsamples {
            return Err(Error::Shape(format!(
                "{} samples, but inf.nsamples = {}",
                self.data.len(),
                self.inf.nsamples
            )));
        }
        let mut out = Vec::with_capacity(self.data.len() * 4);
        encode_all(self.data.iter(), &mut out, Endian::Little);
        Ok(out)
    }

    /// Write `path` (a `.dat` file) and the `.inf` file next to it.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_pair(path.as_ref(), &self.inf, &self.to_bytes()?)
    }
}

/// A PRESTO spectrum: an `.fft` file and its `.inf` file.
///
/// A real FFT of `nsamples` samples holds `nsamples / 2` complex values;
/// PRESTO packs the Nyquist term into the imaginary part of the first one.
#[derive(Debug, Clone, PartialEq)]
pub struct Fft {
    /// The metadata, from the `.inf` file.
    pub inf: Inf,
    /// The Fourier amplitudes.
    pub data: Array1<Complex32>,
}

impl Fft {
    /// Read `path` (an `.fft` file) and the `.inf` file next to it.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let inf = Inf::read(inf_path(path))?;
        Self::from_bytes(inf, &fs::read(path)?)
    }

    /// Decode `.fft` data described by `inf`.
    pub fn from_bytes(inf: Inf, buf: &[u8]) -> Result<Self> {
        let raw = decode_all::<f32>(buf, Endian::Little, ".fft data")?;
        if raw.len() % 2 != 0 {
            return Err(Error::Truncated(".fft data: odd number of floats".into()));
        }
        let data: Array1<Complex32> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| Complex32::new(c[0], c[1]))
            .collect();
        if data.len() as u64 != inf.nsamples / 2 {
            return Err(Error::Shape(format!(
                ".fft file has {} amplitudes, but the .inf file implies {}",
                data.len(),
                inf.nsamples / 2
            )));
        }
        Ok(Fft { inf, data })
    }

    /// Encode the amplitudes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if self.data.len() as u64 != self.inf.nsamples / 2 {
            return Err(Error::Shape(format!(
                "{} amplitudes, but inf.nsamples / 2 = {}",
                self.data.len(),
                self.inf.nsamples / 2
            )));
        }
        let mut out = Vec::with_capacity(self.data.len() * 8);
        for c in &self.data {
            encode_all([&c.re, &c.im], &mut out, Endian::Little);
        }
        Ok(out)
    }

    /// Write `path` (an `.fft` file) and the `.inf` file next to it.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_pair(path.as_ref(), &self.inf, &self.to_bytes()?)
    }
}
