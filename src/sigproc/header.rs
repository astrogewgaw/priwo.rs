//! SIGPROC headers.
//!
//! A header is a sequence of keywords, each a length-prefixed string
//! followed by a binary value, between `HEADER_START` and `HEADER_END`. The
//! keyword set follows SIGPROC's `read_header.c` (SixByNine/sigproc), plus
//! the extra keywords that other tools write (and Python priwo reads).

use std::f64::consts::PI;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::error::{Error, Result};
use crate::io::{ByteReader, ByteWriter, Endian};

const START: &str = "HEADER_START";
const END: &str = "HEADER_END";
const FREQ_START: &str = "FREQUENCY_START";
const FREQ_END: &str = "FREQUENCY_END";
/// Longest keyword accepted; real keywords are at most 15 bytes.
const MAX_KEY_LEN: usize = 80;

trait HeaderValue: Sized {
    fn read(r: &mut ByteReader<'_>, key: &str) -> Result<Self>;
    fn write(&self, w: &mut ByteWriter, key: &str) -> Result<()>;
}

impl HeaderValue for i32 {
    fn read(r: &mut ByteReader<'_>, key: &str) -> Result<Self> {
        r.get(key)
    }
    fn write(&self, w: &mut ByteWriter, _: &str) -> Result<()> {
        w.put(*self);
        Ok(())
    }
}

impl HeaderValue for i64 {
    fn read(r: &mut ByteReader<'_>, key: &str) -> Result<Self> {
        r.get(key)
    }
    fn write(&self, w: &mut ByteWriter, _: &str) -> Result<()> {
        w.put(*self);
        Ok(())
    }
}

impl HeaderValue for f64 {
    fn read(r: &mut ByteReader<'_>, key: &str) -> Result<Self> {
        r.get(key)
    }
    fn write(&self, w: &mut ByteWriter, _: &str) -> Result<()> {
        w.put(*self);
        Ok(())
    }
}

impl HeaderValue for bool {
    fn read(r: &mut ByteReader<'_>, key: &str) -> Result<Self> {
        Ok(r.get::<i8>(key)? != 0)
    }
    fn write(&self, w: &mut ByteWriter, _: &str) -> Result<()> {
        w.put(i8::from(*self));
        Ok(())
    }
}

impl HeaderValue for String {
    fn read(r: &mut ByteReader<'_>, key: &str) -> Result<Self> {
        r.lpstr(key)
    }
    fn write(&self, w: &mut ByteWriter, key: &str) -> Result<()> {
        w.lpstr(self, key)
    }
}

macro_rules! header {
    ($( $(#[$doc:meta])* $field:ident : $ty:ty ),* $(,)?) => {
        /// A SIGPROC header.
        ///
        /// Every keyword is optional. The order in which keywords were read is
        /// remembered, so writing a header that was read reproduces it byte for
        /// byte. Keywords set later are written after those, in the order of
        /// the fields below.
        #[derive(Debug, Clone, PartialEq, Default)]
        pub struct SigprocHeader {
            $( $(#[$doc])* pub $field: Option<$ty>, )*
            /// Per-channel frequencies (MHz), written as `fchannel` keywords
            /// between `FREQUENCY_START` and `FREQUENCY_END`.
            pub frequency_table: Option<Vec<f64>>,
            /// Byte order of the header and data.
            pub endian: Endian,
            order: Vec<&'static str>,
        }

        impl SigprocHeader {
            /// Every keyword, in the default write order.
            const KEYS: &'static [&'static str] = &[$(stringify!($field),)* FREQ_START];

            fn canonical(name: &str) -> Option<&'static str> {
                Self::KEYS.iter().copied().find(|k| *k == name)
            }

            fn read_value(&mut self, key: &str, r: &mut ByteReader<'_>) -> Result<()> {
                match key {
                    $( stringify!($field) => self.$field = Some(<$ty>::read(r, key)?), )*
                    _ => return Err(Error::UnknownKey(key.to_string())),
                }
                Ok(())
            }

            fn is_set(&self, key: &str) -> bool {
                match key {
                    $( stringify!($field) => self.$field.is_some(), )*
                    FREQ_START => self.frequency_table.is_some(),
                    _ => false,
                }
            }

            fn write_value(&self, key: &str, w: &mut ByteWriter) -> Result<()> {
                match key {
                    $( stringify!($field) => if let Some(v) = &self.$field {
                        w.lpstr(key, key)?;
                        v.write(w, key)?;
                    }, )*
                    FREQ_START => if let Some(t) = &self.frequency_table {
                        w.lpstr(FREQ_START, key)?;
                        for f in t {
                            w.lpstr("fchannel", key)?;
                            w.put(*f);
                        }
                        w.lpstr(FREQ_END, key)?;
                    },
                    _ => unreachable!("unknown key {key}"),
                }
                Ok(())
            }
        }
    };
}

header! {
    /// Name of the data file.
    filename: String,
    /// Telescope ID; see [`telescope_name`].
    telescope_id: i32,
    /// Telescope name.
    telescope: String,
    /// Backend ID; see [`machine_name`].
    machine_id: i32,
    /// Backend name.
    machine: String,
    /// Data type; see [`data_type_name`].
    data_type: i32,
    /// Name of the original raw data file.
    rawdatafile: String,
    /// Name of the source.
    source_name: String,
    /// 1 if the data are barycentred.
    barycentric: i32,
    /// 1 if the data are in the pulsar's frame.
    pulsarcentric: i32,
    /// Telescope azimuth at the start (degrees).
    az_start: f64,
    /// Telescope zenith angle at the start (degrees).
    za_start: f64,
    /// Right ascension (J2000), as `hhmmss.s`.
    src_raj: f64,
    /// Declination (J2000), as `ddmmss.s`.
    src_dej: f64,
    /// Start time (MJD).
    tstart: f64,
    /// Sampling time (s).
    tsamp: f64,
    /// Bits per sample.
    nbits: i32,
    /// Number of samples.
    nsamples: i32,
    /// Frequency of the first channel (MHz).
    fch1: f64,
    /// Channel bandwidth (MHz).
    foff: f64,
    /// Frequency of the channel (MHz), outside a frequency table.
    fchannel: f64,
    /// Number of channels.
    nchans: i32,
    /// Number of IFs (polarisations).
    nifs: i32,
    /// Reference DM (pc cm^-3).
    refdm: f64,
    /// Flux density.
    flux: f64,
    /// Folding period (s).
    period: f64,
    /// Number of beams.
    nbeams: i32,
    /// Beam number.
    ibeam: i32,
    /// Header length (bytes).
    hdrlen: i32,
    /// Orbital period.
    pb: f64,
    /// Orbital eccentricity.
    ecc: f64,
    /// Projected semi-major axis.
    asini: f64,
    /// Original header length (bytes).
    orig_hdrlen: i32,
    /// New header length (bytes).
    new_hdrlen: i32,
    /// Sample size (bytes).
    sampsize: i32,
    /// Total bandwidth (MHz).
    bandwidth: f64,
    /// Lowest frequency (MHz).
    fbottom: f64,
    /// Highest frequency (MHz).
    ftop: f64,
    /// Observation date.
    obs_date: String,
    /// Observation time.
    obs_time: String,
    /// Whether 8- and 16-bit samples are signed. Stored as one byte.
    signed: bool,
    /// Acceleration.
    accel: f64,
    /// Number of bins per profile (folded data).
    nbins: i32,
    /// Number of pulses (folded data). A C `long` in SIGPROC, read as 8 bytes,
    /// as written on 64-bit Unix systems.
    npuls: i64,
}

/// Arcseconds to radians.
const ARCSEC_TO_RAD: f64 = PI / (180.0 * 3600.0);

/// Split a SIGPROC `ddmmss.s` value into its parts.
fn sexagesimal(v: f64) -> (bool, i32, i32, f64) {
    let x = v.abs();
    let dd = (x / 10000.0).floor();
    let mm = ((x - dd * 10000.0) / 100.0).floor();
    let ss = x - dd * 10000.0 - mm * 100.0;
    (v < 0.0, dd as i32, mm as i32, ss)
}

impl SigprocHeader {
    /// An empty little-endian header.
    pub fn new() -> Self {
        Self::default()
    }

    /// Parse a header from the start of `buf`. Returns the header and its
    /// length in bytes, which is where the data starts.
    pub fn parse(buf: &[u8]) -> Result<(Self, usize)> {
        let endian = detect_endian(buf)?;
        let mut r = ByteReader::new(buf, endian);
        r.take(4 + START.len(), "HEADER_START")?;
        let mut h = SigprocHeader {
            endian,
            ..Default::default()
        };
        let mut in_table = false;
        loop {
            let key = read_key(&mut r)?;
            match key.as_str() {
                END => break,
                FREQ_START => {
                    in_table = true;
                    h.frequency_table = Some(Vec::new());
                    h.order.push(FREQ_START);
                    continue;
                }
                FREQ_END => {
                    in_table = false;
                    continue;
                }
                "fchannel" if in_table => {
                    let f: f64 = r.get("fchannel")?;
                    h.frequency_table.get_or_insert_with(Vec::new).push(f);
                    continue;
                }
                _ => {}
            }
            let name = Self::canonical(&key).ok_or(Error::UnknownKey(key.clone()))?;
            h.read_value(name, &mut r)?;
            if !h.order.contains(&name) {
                h.order.push(name);
            }
        }
        Ok((h, r.position()))
    }

    /// Parse a header from the start of `buf`.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        Ok(Self::parse(buf)?.0)
    }

    /// Read only the header of a SIGPROC file, however large the file is.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let mut f = File::open(path)?;
        let mut buf = Vec::new();
        let mut chunk = 4096;
        loop {
            let n = (&mut f).take(chunk as u64).read_to_end(&mut buf)?;
            match Self::parse(&buf) {
                Err(Error::Truncated(_)) if n > 0 => chunk *= 2,
                res => return Ok(res?.0),
            }
        }
    }

    /// Encode the header.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut w = ByteWriter::new(self.endian);
        w.lpstr(START, "HEADER_START")?;
        for key in self.write_order() {
            self.write_value(key, &mut w)?;
        }
        w.lpstr(END, "HEADER_END")?;
        Ok(w.buf)
    }

    /// The keywords that will be written, in order.
    pub fn write_order(&self) -> Vec<&'static str> {
        let mut keys: Vec<&'static str> = self
            .order
            .iter()
            .copied()
            .filter(|k| self.is_set(k))
            .collect();
        for k in Self::KEYS {
            if self.is_set(k) && !keys.contains(k) {
                keys.push(k);
            }
        }
        keys
    }

    /// Right ascension as (hours, minutes, seconds).
    pub fn ra_hms(&self) -> Option<(i32, i32, f64)> {
        self.src_raj.map(|v| {
            let (_, h, m, s) = sexagesimal(v);
            (h, m, s)
        })
    }

    /// Declination as (negative?, degrees, arcminutes, arcseconds).
    pub fn dec_dms(&self) -> Option<(bool, i32, i32, f64)> {
        self.src_dej.map(sexagesimal)
    }

    /// Right ascension in radians.
    pub fn ra_rad(&self) -> Option<f64> {
        self.ra_hms()
            .map(|(h, m, s)| 15.0 * ARCSEC_TO_RAD * (60.0 * (60.0 * h as f64 + m as f64) + s))
    }

    /// Declination in radians.
    pub fn dec_rad(&self) -> Option<f64> {
        self.dec_dms().map(|(neg, d, m, s)| {
            let v = ARCSEC_TO_RAD * (60.0 * (60.0 * d as f64 + m as f64) + s);
            if neg { -v } else { v }
        })
    }

    /// Right ascension in degrees.
    pub fn ra_deg(&self) -> Option<f64> {
        self.ra_rad().map(f64::to_degrees)
    }

    /// Declination in degrees.
    pub fn dec_deg(&self) -> Option<f64> {
        self.dec_rad().map(f64::to_degrees)
    }
}

fn detect_endian(buf: &[u8]) -> Result<Endian> {
    for e in [Endian::Little, Endian::Big] {
        let mut r = ByteReader::new(buf, e);
        let n: i32 = r.get("HEADER_START")?;
        if n as usize == START.len() && r.take(START.len(), "HEADER_START")? == START.as_bytes() {
            return Ok(e);
        }
    }
    Err(Error::BadMagic("SIGPROC"))
}

fn read_key(r: &mut ByteReader<'_>) -> Result<String> {
    let at = r.position();
    let n: i32 = r.get("header keyword")?;
    if n <= 0 || n as usize > MAX_KEY_LEN {
        return Err(Error::value(
            "header keyword",
            format!("length {n} at byte {at} is not plausible; corrupt header?"),
        ));
    }
    let b = r.take(n as usize, "header keyword")?;
    String::from_utf8(b.to_vec()).map_err(|_| Error::value("header keyword", "not valid UTF-8"))
}

/// The telescope named by a SIGPROC `telescope_id`.
///
/// IDs 0–10, 64, 65 and 82 follow SIGPROC's `aliases.c`. The others follow
/// the IDs other tools use. ID 9 is "140ft" in SIGPROC but "ATA" in some
/// other tools; SIGPROC's name is used here.
pub fn telescope_name(id: i32) -> Option<&'static str> {
    Some(match id {
        0 => "Fake",
        1 => "Arecibo",
        2 => "Ooty",
        3 => "Nancay",
        4 => "Parkes",
        5 => "Jodrell",
        6 => "GBT",
        7 => "GMRT",
        8 => "Effelsberg",
        9 => "140ft",
        10 => "SRT",
        11 => "LOFAR",
        12 => "VLA",
        20 => "CHIME",
        21 => "FAST",
        30 => "MWA",
        40 => "NC",
        41 => "NGNC",
        64 => "MeerKAT",
        65 => "KAT-7",
        82 => "eMerlin",
        _ => return None,
    })
}

/// The backend named by a SIGPROC `machine_id`.
///
/// IDs follow SIGPROC's `aliases.c`, with the others that other tools use.
pub fn machine_name(id: i32) -> Option<&'static str> {
    Some(match id {
        0 => "FAKE",
        1 => "PSPM",
        2 => "WAPP",
        3 => "AOFTM",
        4 => "BPP",
        5 => "OOTY",
        6 => "SCAMP",
        7 => "GMRTFB",
        8 => "PULSAR2000",
        9 => "PARSPEC",
        10 => "BPSR",
        11 => "COBALT",
        12 => "PDEV",
        14 => "GMRTNEW",
        20 => "CHIME+PSR",
        30 => "MWA-VCS",
        31 => "MWAX-VCS",
        32 => "MWAX-RTB",
        40 => "ADU",
        41 => "iTPM",
        64 => "KAT",
        65 => "KAT-DC2",
        82 => "loft-e",
        83 => "ROACH",
        88 => "AT-PAF",
        _ => return None,
    })
}

/// The kind of data named by a SIGPROC `data_type`.
pub fn data_type_name(id: i32) -> Option<&'static str> {
    Some(match id {
        0 => "raw data",
        1 => "filterbank",
        2 => "time series",
        3 => "pulse profiles",
        4 => "amplitude spectrum",
        5 => "complex spectrum",
        6 => "dedispersed subbands",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> SigprocHeader {
        SigprocHeader {
            source_name: Some("J0534+2200".into()),
            nbits: Some(8),
            nchans: Some(4),
            src_raj: Some(53431.9),
            src_dej: Some(-220052.0),
            signed: Some(true),
            npuls: Some(1 << 40),
            frequency_table: Some(vec![1400.0, 1399.0]),
            ..Default::default()
        }
    }

    #[test]
    fn round_trip_both_endians() {
        for e in [Endian::Little, Endian::Big] {
            let h = SigprocHeader {
                endian: e,
                ..sample()
            };
            let b = h.to_bytes().unwrap();
            let (g, n) = SigprocHeader::parse(&b).unwrap();
            assert_eq!(n, b.len());
            assert_eq!(g.to_bytes().unwrap(), b);
            assert_eq!(g.endian, e);
            assert_eq!(g.npuls, Some(1 << 40));
            assert_eq!(g.frequency_table, Some(vec![1400.0, 1399.0]));
        }
    }

    #[test]
    fn errors() {
        let b = sample().to_bytes().unwrap();
        assert!(matches!(
            SigprocHeader::parse(&b[..b.len() - 3]),
            Err(Error::Truncated(_))
        ));
        assert!(matches!(
            SigprocHeader::parse(b"garbage garbage"),
            Err(Error::BadMagic(_))
        ));
        let mut w = ByteWriter::new(Endian::Little);
        w.lpstr(START, "").unwrap();
        w.lpstr("bogus_key", "").unwrap();
        match SigprocHeader::parse(&w.buf) {
            Err(Error::UnknownKey(k)) => assert_eq!(k, "bogus_key"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn coordinates() {
        let h = sample();
        let (hh, mm, ss) = h.ra_hms().unwrap();
        assert!(hh == 5 && mm == 34 && (ss - 31.9).abs() < 1e-9);
        let (neg, d, m, _) = h.dec_dms().unwrap();
        assert!(neg && d == 22 && m == 0);
        assert!((h.ra_deg().unwrap() - 83.6329).abs() < 1e-4);
        assert!((h.dec_deg().unwrap() + 22.01444).abs() < 1e-4);
    }
}
