//! Packing and unpacking of 1-, 2- and 4-bit samples.
//!
//! A port of `include/priwo/bits.h` from the C++ priwo.

use crate::error::{Error, Result};

/// Order in which sub-byte samples are stored within a byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BitOrder {
    /// The first sample lives in the lowest bits. SIGPROC uses this.
    #[default]
    Little,
    /// The first sample lives in the highest bits. PSRFITS uses this.
    Big,
}

fn check_nbits(nbits: u32) -> Result<()> {
    match nbits {
        1 | 2 | 4 => Ok(()),
        _ => Err(Error::value("nbits", format!("{nbits} is not 1, 2 or 4"))),
    }
}

/// Unpack every sample in `packed`, one sample per output byte.
pub fn unpack(packed: &[u8], nbits: u32, order: BitOrder) -> Result<Vec<u8>> {
    check_nbits(nbits)?;
    let per = (8 / nbits) as usize;
    let mask = ((1u16 << nbits) - 1) as u8;
    let mut out = vec![0u8; packed.len() * per];
    for (byte, chunk) in packed.iter().zip(out.chunks_exact_mut(per)) {
        for j in 0..per {
            let k = match order {
                BitOrder::Little => j,
                BitOrder::Big => per - 1 - j,
            };
            chunk[k] = (byte >> (j as u32 * nbits)) & mask;
        }
    }
    Ok(out)
}

/// Pack one-sample-per-byte `samples` into `nbits`-bit samples.
///
/// The number of samples must fill whole bytes, and every sample must fit in
/// `nbits`; otherwise this fails instead of silently masking.
pub fn pack(samples: &[u8], nbits: u32, order: BitOrder) -> Result<Vec<u8>> {
    check_nbits(nbits)?;
    let per = (8 / nbits) as usize;
    if !samples.len().is_multiple_of(per) {
        return Err(Error::Shape(format!(
            "{} samples of {nbits} bits do not fill whole bytes",
            samples.len()
        )));
    }
    let mask = ((1u16 << nbits) - 1) as u8;
    if let Some(&bad) = samples.iter().find(|&&s| s > mask) {
        return Err(Error::value(
            "data",
            format!("sample value {bad} does not fit in {nbits} bits"),
        ));
    }
    Ok(samples
        .chunks_exact(per)
        .map(|chunk| {
            (0..per).fold(0u8, |byte, j| {
                let k = match order {
                    BitOrder::Little => j,
                    BitOrder::Big => per - 1 - j,
                };
                byte | (chunk[k] << (j as u32 * nbits))
            })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_all_widths_and_orders() {
        let bytes: Vec<u8> = (0..=255).collect();
        for nbits in [1, 2, 4] {
            for order in [BitOrder::Little, BitOrder::Big] {
                let s = unpack(&bytes, nbits, order).unwrap();
                assert_eq!(s.len(), 256 * 8 / nbits as usize);
                assert_eq!(pack(&s, nbits, order).unwrap(), bytes);
            }
        }
    }

    #[test]
    fn bit_order() {
        assert_eq!(unpack(&[0b0000_0001], 4, BitOrder::Little).unwrap(), [1, 0]);
        assert_eq!(unpack(&[0b0000_0001], 4, BitOrder::Big).unwrap(), [0, 1]);
        assert_eq!(
            unpack(&[0b1110_0100], 2, BitOrder::Little).unwrap(),
            [0, 1, 2, 3]
        );
    }

    #[test]
    fn rejects_bad_input() {
        assert!(pack(&[1, 0, 1], 1, BitOrder::Little).is_err());
        assert!(pack(&[7, 0, 0, 0], 2, BitOrder::Little).is_err());
        assert!(unpack(&[0], 3, BitOrder::Little).is_err());
    }
}
