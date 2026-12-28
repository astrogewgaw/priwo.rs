//! PRESTO folded data (`.pfd`) files.
//!
//! The layout is PRESTO's `prepfoldinfo` (`include/prepfold.h`), as written
//! by `write_prepfoldinfo` and read by `read_prepfoldinfo`.

use std::fs;
use std::path::Path;

use ndarray::{Array1, Array3};

use crate::error::{Error, Result};
use crate::io::{ByteReader, ByteWriter, Endian, write_file};

/// A best-fit (or folding) period and its derivatives, with the power.
///
/// PRESTO's `position` struct is `{float pow; double p1, p2, p3;}`: on disk
/// the power is followed by 4 bytes of padding, which priwo keeps so that a
/// file round-trips byte for byte.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Position {
    /// The power (signal strength).
    pub power: f32,
    /// Period (s), or frequency (Hz) for [`Pfd::fold`].
    pub p1: f64,
    /// Period derivative, or frequency derivative for [`Pfd::fold`].
    pub p2: f64,
    /// Second period derivative, or second frequency derivative for
    /// [`Pfd::fold`].
    pub p3: f64,
    pad: [u8; 4],
}

impl Position {
    /// A position with zero padding.
    pub fn new(power: f32, p1: f64, p2: f64, p3: f64) -> Self {
        Position {
            power,
            p1,
            p2,
            p3,
            pad: [0; 4],
        }
    }

    fn read(r: &mut ByteReader<'_>, what: &str) -> Result<Self> {
        let power = r.get(what)?;
        let pad = r.take(4, what)?.try_into().expect("4 bytes");
        Ok(Position {
            power,
            pad,
            p1: r.get(what)?,
            p2: r.get(what)?,
            p3: r.get(what)?,
        })
    }

    fn write(&self, w: &mut ByteWriter) {
        w.put(self.power);
        w.bytes(&self.pad);
        w.put(self.p1);
        w.put(self.p2);
        w.put(self.p3);
    }
}

/// Barycentric orbital parameters used in the fold.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Orbit {
    /// Orbital period (s).
    pub p: f64,
    /// Eccentricity.
    pub e: f64,
    /// Projected semi-major axis (lt-s).
    pub x: f64,
    /// Longitude of periastron (deg).
    pub w: f64,
    /// Time since periastron (s).
    pub t: f64,
    /// Orbital period derivative (s/yr).
    pub pd: f64,
    /// Advance of periastron (deg/yr).
    pub wd: f64,
}

/// RA and DEC of a file without a position (an older `.pfd` file).
pub const UNKNOWN: &str = "Unknown";

/// Whether `bytes` can be a PRESTO position string: digits, `:`, `.`, `-`
/// and NUL only (as PRESTO's `read_prepfoldinfo` checks).
fn is_position(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .all(|&b| b.is_ascii_digit() || matches!(b, b':' | b'.' | b'-' | 0))
}

/// A fixed 16-byte, NUL-padded string, remembering its original bytes.
#[derive(Debug, Clone, PartialEq, Default)]
struct Fixed16 {
    raw: [u8; 16],
}

impl Fixed16 {
    fn text(&self) -> Result<String> {
        let end = self.raw.iter().position(|&b| b == 0).unwrap_or(16);
        String::from_utf8(self.raw[..end].to_vec())
            .map_err(|_| Error::value("RA/DEC", "not valid UTF-8"))
    }

    /// The bytes to write for `s`: the original bytes if `s` is unchanged.
    fn encode(&self, s: &str, what: &str) -> Result<[u8; 16]> {
        if self.text().ok().as_deref() == Some(s) {
            return Ok(self.raw);
        }
        let b = s.as_bytes();
        if b.len() > 16 {
            return Err(Error::value(what, "longer than 16 bytes"));
        }
        if !is_position(b) {
            return Err(Error::value(what, "must be digits, `:`, `.` and `-` only"));
        }
        let mut raw = [0u8; 16];
        raw[..b.len()].copy_from_slice(b);
        Ok(raw)
    }
}

/// A PRESTO `.pfd` file.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Pfd {
    /// Number of channels in the original data.
    pub nchan: i32,
    /// Minimum period step size (profile bins).
    pub pstep: i32,
    /// Minimum period-derivative step size (profile bins).
    pub pdstep: i32,
    /// Minimum DM step size (profile bins).
    pub dmstep: i32,
    /// `2 * ndmfact * nbins + 1` DMs are searched.
    pub ndmfact: i32,
    /// `2 * npfact * nbins + 1` periods and period derivatives are searched.
    pub npfact: i32,
    /// The folded data file.
    pub filename: String,
    /// The candidate's name.
    pub candname: String,
    /// The telescope.
    pub telescope: String,
    /// The PGPLOT device.
    pub pgdev: String,
    /// J2000 right ascension, `hh:mm:ss.ssss` (at most 16 bytes); [`UNKNOWN`]
    /// for an older file without a position.
    pub ra: String,
    /// J2000 declination, `dd:mm:ss.ssss` (at most 16 bytes); [`UNKNOWN`] for
    /// an older file without a position. With both `ra` and `dec` set to
    /// [`UNKNOWN`], the file is written in the older layout.
    pub dec: String,
    /// Sampling time (s).
    pub dt: f64,
    /// Fraction of the observation at which folding started.
    pub start_t: f64,
    /// Fraction of the observation at which folding ended.
    pub end_t: f64,
    /// Topocentric epoch (MJD).
    pub tepoch: f64,
    /// Barycentric epoch (MJD).
    pub bepoch: f64,
    /// Average topocentric velocity (v/c).
    pub avgvoverc: f64,
    /// Centre of the lowest channel (MHz).
    pub lofreq: f64,
    /// Channel width (MHz).
    pub chan_wid: f64,
    /// Best DM (pc cm^-3).
    pub bestdm: f64,
    /// Best topocentric period and derivatives.
    pub topo: Position,
    /// Best barycentric period and derivatives.
    pub bary: Position,
    /// Frequency and derivatives used to fold: f (Hz), fd, fdd.
    pub fold: Position,
    /// Orbital parameters used to fold.
    pub orbit: Orbit,
    /// Trial DMs.
    pub dms: Array1<f64>,
    /// Trial periods (s).
    pub periods: Array1<f64>,
    /// Trial period derivatives.
    pub pdots: Array1<f64>,
    /// The profiles, with shape `(npart, nsub, nbins)`.
    pub profs: Array3<f64>,
    /// Statistics of each profile, with shape `(npart, nsub, 7)`: numdata,
    /// data_avg, data_var, numprof, prof_avg, prof_var, redchi.
    pub stats: Array3<f64>,
    /// Byte order of the file.
    pub endian: Endian,
    raw_ra: Fixed16,
    raw_dec: Fixed16,
}

fn count(n: i32, what: &str) -> Result<usize> {
    usize::try_from(n).map_err(|_| Error::value(what, format!("{n} is negative")))
}

impl Pfd {
    /// Parse a `.pfd` file held in memory.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        // PRESTO writes native byte order. Five small counts come first: if
        // they look huge, the file is byte-swapped.
        let mut r = ByteReader::new(buf, Endian::Little);
        let head = r.get_n::<i32>(5, "pfd header")?;
        let endian = if head.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0) > 100_000 {
            Endian::Big
        } else {
            Endian::Little
        };
        let mut r = ByteReader::new(buf, endian);
        let mut int = |what: &str| -> Result<i32> { r.get(what) };
        let ndms = int("numdms")?;
        let nperiods = int("numperiods")?;
        let npdots = int("numpdots")?;
        let nsub = int("nsub")?;
        let npart = int("npart")?;
        let nbins = int("proflen")?;
        let nchan = int("numchan")?;
        let pstep = int("pstep")?;
        let pdstep = int("pdstep")?;
        let dmstep = int("dmstep")?;
        let ndmfact = int("ndmfact")?;
        let npfact = int("npfact")?;
        let filename = r.lpstr("filenm")?;
        let candname = r.lpstr("candnm")?;
        let telescope = r.lpstr("telescope")?;
        let pgdev = r.lpstr("pgdev")?;
        // Older files have no RA/DEC strings: there, these 16 bytes are
        // already dt and startT.
        let first: [u8; 16] = r.take(16, "rastr")?.try_into().expect("16 bytes");
        let has_position = is_position(&first);
        let (raw_ra, raw_dec, dt, start_t) = if has_position {
            let dec: [u8; 16] = r.take(16, "decstr")?.try_into().expect("16 bytes");
            let dt = r.get("dt")?;
            let start_t = r.get("startT")?;
            (Fixed16 { raw: first }, Fixed16 { raw: dec }, dt, start_t)
        } else {
            let mut b = ByteReader::new(&first, endian);
            let dt = b.get("dt")?;
            let start_t = b.get("startT")?;
            (Fixed16::default(), Fixed16::default(), dt, start_t)
        };
        let mut dbl = |what: &str| -> Result<f64> { r.get(what) };
        let end_t = dbl("endT")?;
        let tepoch = dbl("tepoch")?;
        let bepoch = dbl("bepoch")?;
        let avgvoverc = dbl("avgvoverc")?;
        let lofreq = dbl("lofreq")?;
        let chan_wid = dbl("chan_wid")?;
        let bestdm = dbl("bestdm")?;
        let topo = Position::read(&mut r, "topo")?;
        let bary = Position::read(&mut r, "bary")?;
        let fold = Position::read(&mut r, "fold")?;
        let o = r.get_n::<f64>(7, "orb")?;
        let orbit = Orbit {
            p: o[0],
            e: o[1],
            x: o[2],
            w: o[3],
            t: o[4],
            pd: o[5],
            wd: o[6],
        };
        let (ndms, nperiods, npdots) = (
            count(ndms, "numdms")?,
            count(nperiods, "numperiods")?,
            count(npdots, "numpdots")?,
        );
        let (nsub, npart, nbins) = (
            count(nsub, "nsub")?,
            count(npart, "npart")?,
            count(nbins, "proflen")?,
        );
        let dms = Array1::from(r.get_n::<f64>(ndms, "dms")?);
        let periods = Array1::from(r.get_n::<f64>(nperiods, "periods")?);
        let pdots = Array1::from(r.get_n::<f64>(npdots, "pdots")?);
        let size = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| Error::value("rawfolds", "array size overflows"))
        };
        let nprof = size(npart, nsub)?;
        let profs = Array3::from_shape_vec(
            (npart, nsub, nbins),
            r.get_n::<f64>(size(nprof, nbins)?, "rawfolds")?,
        )
        .expect("size read above");
        let stats =
            Array3::from_shape_vec((npart, nsub, 7), r.get_n::<f64>(size(nprof, 7)?, "stats")?)
                .expect("size read above");
        if !r.remaining().is_empty() {
            return Err(Error::Shape(format!(
                "{} unexpected bytes after the stats",
                r.remaining().len()
            )));
        }
        Ok(Pfd {
            nchan,
            pstep,
            pdstep,
            dmstep,
            ndmfact,
            npfact,
            filename,
            candname,
            telescope,
            pgdev,
            ra: if has_position {
                raw_ra.text()?
            } else {
                UNKNOWN.into()
            },
            dec: if has_position {
                raw_dec.text()?
            } else {
                UNKNOWN.into()
            },
            dt,
            start_t,
            end_t,
            tepoch,
            bepoch,
            avgvoverc,
            lofreq,
            chan_wid,
            bestdm,
            topo,
            bary,
            fold,
            orbit,
            dms,
            periods,
            pdots,
            profs,
            stats,
            endian,
            raw_ra,
            raw_dec,
        })
    }

    /// Read a `.pfd` file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&fs::read(path)?)
    }

    /// Encode the file, after checking that the arrays agree in shape.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let (npart, nsub, nbins) = self.profs.dim();
        if self.stats.dim() != (npart, nsub, 7) {
            return Err(Error::Shape(format!(
                "stats have shape {:?}, expected {:?}",
                self.stats.dim(),
                (npart, nsub, 7)
            )));
        }
        // With no position, the file is written in the older layout.
        let has_position = !(self.ra == UNKNOWN && self.dec == UNKNOWN);
        let (ra, dec) = if has_position {
            (
                self.raw_ra.encode(&self.ra, "ra")?,
                self.raw_dec.encode(&self.dec, "dec")?,
            )
        } else {
            ([0u8; 16], [0u8; 16])
        };
        let int =
            |n: usize, what: &str| i32::try_from(n).map_err(|_| Error::value(what, "too large"));
        let mut w = ByteWriter::new(self.endian);
        for (n, what) in [
            (self.dms.len(), "numdms"),
            (self.periods.len(), "numperiods"),
            (self.pdots.len(), "numpdots"),
            (nsub, "nsub"),
            (npart, "npart"),
            (nbins, "proflen"),
        ] {
            w.put(int(n, what)?);
        }
        for v in [
            self.nchan,
            self.pstep,
            self.pdstep,
            self.dmstep,
            self.ndmfact,
            self.npfact,
        ] {
            w.put(v);
        }
        w.lpstr(&self.filename, "filename")?;
        w.lpstr(&self.candname, "candname")?;
        w.lpstr(&self.telescope, "telescope")?;
        w.lpstr(&self.pgdev, "pgdev")?;
        if has_position {
            w.bytes(&ra);
            w.bytes(&dec);
        }
        for v in [
            self.dt,
            self.start_t,
            self.end_t,
            self.tepoch,
            self.bepoch,
            self.avgvoverc,
            self.lofreq,
            self.chan_wid,
            self.bestdm,
        ] {
            w.put(v);
        }
        self.topo.write(&mut w);
        self.bary.write(&mut w);
        self.fold.write(&mut w);
        let o = &self.orbit;
        w.put_all(&[o.p, o.e, o.x, o.w, o.t, o.pd, o.wd]);
        w.put_all(self.dms.iter());
        w.put_all(self.periods.iter());
        w.put_all(self.pdots.iter());
        w.put_all(self.profs.iter());
        w.put_all(self.stats.iter());
        Ok(w.buf)
    }

    /// Write the file. Nothing is written if the data are invalid.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_file(path.as_ref(), &self.to_bytes()?)
    }

    /// Number of sub-integrations.
    pub fn npart(&self) -> usize {
        self.profs.dim().0
    }

    /// Number of subbands.
    pub fn nsub(&self) -> usize {
        self.profs.dim().1
    }

    /// Number of bins per profile.
    pub fn nbins(&self) -> usize {
        self.profs.dim().2
    }

    /// Folding period (s), from the folding frequency. Zero if that is zero.
    pub fn fold_p(&self) -> f64 {
        let f = self.fold.p1;
        if f == 0.0 { 0.0 } else { 1.0 / f }
    }

    /// Folding period derivative, from the folding frequency derivatives.
    pub fn fold_pd(&self) -> f64 {
        let (f, fd) = (self.fold.p1, self.fold.p2);
        if f == 0.0 { 0.0 } else { -fd / (f * f) }
    }

    /// Folding second period derivative.
    pub fn fold_pdd(&self) -> f64 {
        let (f, fd, fdd) = (self.fold.p1, self.fold.p2, self.fold.p3);
        if f == 0.0 {
            0.0
        } else {
            2.0 * fd * fd / (f * f * f) - fdd / (f * f)
        }
    }
}
