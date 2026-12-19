//! SIGPROC filterbank (`.fil`) and time series (`.tim`) files.
//!
//! Reference: SIGPROC (<https://github.com/SixByNine/sigproc>).

mod fil;
mod header;
mod tim;

pub use fil::Filterbank;
pub use header::{SigprocHeader, data_type_name, machine_name, telescope_name};
pub use tim::TimeSeries;

use ndarray::Array1;

use crate::array::{DType, DynArray1};
use crate::bits::{self, BitOrder};
use crate::error::{Error, Result};
use crate::io::{Endian, Pod, decode_all, encode_all};

/// The element type that `nbits` and `signed` call for. 1-, 2- and 4-bit
/// samples are unpacked to one `u8` per sample.
pub(crate) fn dtype_for(h: &SigprocHeader) -> Result<DType> {
    let nbits = h.nbits.ok_or_else(|| Error::Missing("nbits".into()))?;
    let signed = h.signed.unwrap_or(false);
    Ok(match nbits {
        1 | 2 | 4 => DType::U8,
        8 if signed => DType::I8,
        8 => DType::U8,
        16 if signed => DType::I16,
        16 => DType::U16,
        32 => DType::F32,
        64 => DType::F64,
        n => return Err(Error::Unsupported(format!("{n}-bit SIGPROC data"))),
    })
}

/// Decode the payload after the header into a flat array, in file order.
pub(crate) fn decode(payload: &[u8], h: &SigprocHeader) -> Result<DynArray1> {
    let e = h.endian;
    let what = "SIGPROC data";
    let dtype = dtype_for(h)?;
    let nbits = h.nbits.unwrap_or_default() as u32;
    Ok(match dtype {
        DType::U8 if nbits < 8 => DynArray1::U8(Array1::from(bits::unpack(
            payload,
            nbits,
            BitOrder::Little,
        )?)),
        DType::U8 => DynArray1::U8(Array1::from(payload.to_vec())),
        DType::I8 => DynArray1::I8(Array1::from(decode_all::<i8>(payload, e, what)?)),
        DType::U16 => DynArray1::U16(Array1::from(decode_all::<u16>(payload, e, what)?)),
        DType::I16 => DynArray1::I16(Array1::from(decode_all::<i16>(payload, e, what)?)),
        DType::F32 => DynArray1::F32(Array1::from(decode_all::<f32>(payload, e, what)?)),
        DType::F64 => DynArray1::F64(Array1::from(decode_all::<f64>(payload, e, what)?)),
    })
}

/// Check that data of type `got` can be written with this header.
pub(crate) fn check_dtype(h: &SigprocHeader, got: DType) -> Result<()> {
    let expected = dtype_for(h)?;
    if got != expected {
        return Err(Error::DType {
            expected: format!(
                "{expected} (nbits = {}, signed = {})",
                h.nbits.unwrap_or_default(),
                h.signed.unwrap_or(false)
            ),
            got: got.to_string(),
        });
    }
    Ok(())
}

/// Encode samples given in file order.
pub(crate) fn encode<'a, T: Pod>(
    samples: impl Iterator<Item = &'a T>,
    nbits: u32,
    e: Endian,
    out: &mut Vec<u8>,
) -> Result<()> {
    if nbits < 8 {
        // Only reached for u8 data (checked by `check_dtype`).
        let raw: Vec<u8> = samples
            .map(|v| {
                let mut b = Vec::with_capacity(1);
                v.put(&mut b, e);
                b[0]
            })
            .collect();
        out.extend(bits::pack(&raw, nbits, BitOrder::Little)?);
    } else {
        encode_all(samples, out, e);
    }
    Ok(())
}
