//! PRESTO info (`.inf`) files.
//!
//! Follows `readinf`/`writeinf` in PRESTO's `src/ioinf.c`. Writing an `.inf`
//! file that PRESTO wrote reproduces it byte for byte.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::cfmt;
use crate::error::{Error, Result};
use crate::io::write_file;
use crate::mjd::Mjd;

/// The telescope name PRESTO uses for simulated data. Such files omit the
/// observation details and the EM band section.
pub const ARTIFICIAL: &str = "None (Artificial Data Set)";

const NOTES: &str = "Any additional notes:";

/// The EM band, and the details PRESTO records for it.
#[derive(Debug, Clone, PartialEq)]
pub enum Band {
    /// Radio data.
    Radio {
        /// Beam diameter (arcsec).
        beam_diameter: f64,
        /// Dispersion measure (pc cm^-3).
        dm: f64,
        /// Central frequency of the lowest channel (MHz).
        freq: f64,
        /// Total bandwidth (MHz).
        bandwidth: f64,
        /// Number of channels.
        nchan: i64,
        /// Channel bandwidth (MHz).
        chan_width: f64,
    },
    /// X-ray or gamma-ray data.
    HighEnergy {
        /// `"X-ray"` or `"Gamma"`.
        name: String,
        /// Field-of-view diameter (arcsec).
        fov: f64,
        /// Central energy (keV).
        energy: f64,
        /// Energy bandpass (keV).
        energy_band: f64,
    },
    /// Infrared, optical or ultraviolet data.
    Optical {
        /// `"IR"`, `"Optical"` or `"UV"`.
        name: String,
        /// Photometric filter.
        filter: String,
        /// Field-of-view diameter (arcsec).
        fov: f64,
        /// Central wavelength (nm).
        wavelength: f64,
        /// Bandpass (nm).
        waveband: f64,
    },
}

impl Band {
    /// The band's name, as written in the file.
    pub fn name(&self) -> &str {
        match self {
            Band::Radio { .. } => "Radio",
            Band::HighEnergy { name, .. } | Band::Optical { name, .. } => name,
        }
    }
}

/// A PRESTO `.inf` file.
#[derive(Debug, Clone, PartialEq)]
pub struct Inf {
    /// Data file name without suffix.
    pub filename: String,
    /// Telescope; [`ARTIFICIAL`] for simulated data.
    pub telescope: String,
    /// Instrument.
    pub instrument: String,
    /// Object observed.
    pub object: String,
    /// J2000 right ascension, `hh:mm:ss.ssss`.
    pub ra: String,
    /// J2000 declination, `dd:mm:ss.ssss`.
    pub dec: String,
    /// Observer.
    pub observer: String,
    /// Integer part of the epoch (MJD).
    pub mjd_i: i64,
    /// Fractional part of the epoch (MJD), in `[0, 1)`.
    pub mjd_f: f64,
    /// Whether the data are barycentred.
    pub barycentered: bool,
    /// Number of samples in the time series.
    pub nsamples: u64,
    /// Sampling time (s).
    pub dt: f64,
    /// On/off sample pairs, if the data have breaks; empty otherwise.
    pub onoff: Vec<(u64, u64)>,
    /// EM band and its details; `None` for simulated data.
    pub band: Option<Band>,
    /// Analyst.
    pub analyst: String,
    /// Free-form notes. Lines after the first keep their indentation.
    pub notes: String,
    /// Whether to write the pre-2014 labels `(1=yes, 0=no)` and `(Mhz)`.
    /// Set when reading a file that uses them.
    pub legacy_labels: bool,
    /// Whether lines end in `\r\n` rather than `\n`. Set when reading a
    /// file that uses them.
    pub crlf: bool,
}

/// A line split into its label and value.
struct Line<'a> {
    no: usize,
    label: &'a str,
    value: &'a str,
}

/// Split `label = value` as PRESTO does: at column 40 if there is an `=`
/// there, otherwise at the last `=`. An empty value reads as `"Unknown"`.
fn split(no: usize, line: &str) -> Result<Line<'_>> {
    let at = if line.as_bytes().get(40) == Some(&b'=') {
        40
    } else {
        line.rfind('=')
            .ok_or_else(|| Error::parse(no, format!("no `=` in `{line}`")))?
    };
    let value = line[at + 1..].trim();
    Ok(Line {
        no,
        label: line[..at].trim(),
        value: if value.is_empty() { "Unknown" } else { value },
    })
}

fn num<T: std::str::FromStr>(l: &Line<'_>) -> Result<T> {
    l.value
        .parse()
        .map_err(|_| Error::parse(l.no, format!("`{}` is not a number ({})", l.value, l.label)))
}

/// Normalise the pre-2014 labels. Returns whether the label was a legacy one.
fn modern(label: &str) -> (String, bool) {
    let m = label
        .replace("(1=yes, 0=no)", "(1 yes, 0 no)")
        .replace("(Mhz)", "(MHz)");
    let legacy = m != label;
    (m, legacy)
}

impl Inf {
    /// Parse an `.inf` file.
    pub fn parse(text: &str) -> Result<Self> {
        let crlf = text.contains("\r\n");
        let text = &text.replace("\r\n", "\n");
        let (head, notes) = match text.find(&format!(" {NOTES}")) {
            Some(i) => (&text[..i], &text[i..]),
            None => {
                return Err(Error::Missing(NOTES.into()));
            }
        };
        let mut inf = Inf {
            filename: String::new(),
            telescope: String::new(),
            instrument: String::new(),
            object: String::new(),
            ra: String::new(),
            dec: String::new(),
            observer: String::new(),
            mjd_i: 0,
            mjd_f: 0.0,
            barycentered: false,
            nsamples: 0,
            dt: 0.0,
            onoff: Vec::new(),
            band: None,
            analyst: String::new(),
            notes: String::new(),
            legacy_labels: false,
            crlf,
        };
        let mut seen_mjd = false;
        let mut band: Option<String> = None;
        let mut fields: Vec<(String, Line<'_>)> = Vec::new();
        for (i, raw) in head.lines().enumerate() {
            if raw.trim().is_empty() {
                continue;
            }
            let l = split(i + 1, raw)?;
            let (label, legacy) = modern(l.label);
            inf.legacy_labels |= legacy;
            match label.as_str() {
                "Data file name without suffix" => inf.filename = l.value.into(),
                "Telescope used" => inf.telescope = l.value.into(),
                "Instrument used" => inf.instrument = l.value.into(),
                "Object being observed" => inf.object = l.value.into(),
                "J2000 Right Ascension (hh:mm:ss.ssss)" => inf.ra = l.value.into(),
                "J2000 Declination     (dd:mm:ss.ssss)" => inf.dec = l.value.into(),
                "Data observed by" => inf.observer = l.value.into(),
                "Epoch of observation (MJD)" => {
                    let (ip, fp) = l.value.split_once('.').ok_or_else(|| {
                        Error::parse(l.no, format!("cannot parse MJD `{}`", l.value))
                    })?;
                    inf.mjd_i = ip.trim().parse().map_err(|_| {
                        Error::parse(l.no, format!("cannot parse MJD `{}`", l.value))
                    })?;
                    inf.mjd_f = format!("0.{fp}").parse().map_err(|_| {
                        Error::parse(l.no, format!("cannot parse MJD `{}`", l.value))
                    })?;
                    seen_mjd = true;
                }
                "Barycentered?           (1 yes, 0 no)" => inf.barycentered = num::<i64>(&l)? != 0,
                "Number of bins in the time series" => {
                    inf.nsamples = num::<f64>(&l)? as u64;
                }
                "Width of each time series bin (sec)" => inf.dt = num(&l)?,
                "Any breaks in the data? (1 yes, 0 no)" => {}
                s if s.starts_with("On/Off bin pair") => {
                    let (a, b) = l.value.split_once(',').ok_or_else(|| {
                        Error::parse(l.no, format!("cannot parse on/off pair `{}`", l.value))
                    })?;
                    let p = |s: &str| {
                        s.trim().parse::<f64>().map(|v| v as u64).map_err(|_| {
                            Error::parse(l.no, format!("cannot parse on/off pair `{}`", l.value))
                        })
                    };
                    inf.onoff.push((p(a)?, p(b)?));
                }
                "Type of observation (EM band)" => band = Some(l.value.into()),
                "Data analyzed by" => inf.analyst = l.value.into(),
                _ => fields.push((label, l)),
            }
        }
        if !inf.is_artificial() && !seen_mjd {
            return Err(Error::Missing("Epoch of observation (MJD)".into()));
        }

        // The band-specific fields.
        let mut get = |label: &str| -> Result<Line<'_>> {
            let i = fields
                .iter()
                .position(|(l, _)| l == label)
                .ok_or_else(|| Error::Missing(label.into()))?;
            Ok(fields.remove(i).1)
        };
        inf.band = match band.as_deref() {
            None => None,
            Some("Radio") => Some(Band::Radio {
                beam_diameter: num(&get("Beam diameter (arcsec)")?)?,
                dm: num(&get("Dispersion measure (cm-3 pc)")?)?,
                freq: num(&get("Central freq of low channel (MHz)")?)?,
                bandwidth: num(&get("Total bandwidth (MHz)")?)?,
                nchan: num(&get("Number of channels")?)?,
                chan_width: num(&get("Channel bandwidth (MHz)")?)?,
            }),
            Some(name @ ("X-ray" | "Gamma")) => Some(Band::HighEnergy {
                name: name.into(),
                fov: num(&get("Field-of-view diameter (arcsec)")?)?,
                energy: num(&get("Central energy (kev)")?)?,
                energy_band: num(&get("Energy bandpass (kev)")?)?,
            }),
            Some(name) => Some(Band::Optical {
                name: name.into(),
                filter: get("Photometric filter used")?.value.into(),
                fov: num(&get("Field-of-view diameter (arcsec)")?)?,
                wavelength: num(&get("Central wavelength (nm)")?)?,
                waveband: num(&get("Bandpass (nm)")?)?,
            }),
        };
        if let Some((label, l)) = fields.first() {
            return Err(Error::parse(l.no, format!("unknown label `{label}`")));
        }

        // PRESTO writes "    %s\n\n" after the notes label.
        let body = notes.split_once('\n').map_or("", |(_, b)| b);
        let body = body.strip_prefix("    ").unwrap_or(body);
        inf.notes = body.strip_suffix("\n\n").unwrap_or(body).to_string();
        Ok(inf)
    }

    /// Parse an `.inf` file from bytes.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        Self::parse(std::str::from_utf8(buf).map_err(|_| Error::value("inf", "not valid UTF-8"))?)
    }

    /// Read an `.inf` file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::parse(&fs::read_to_string(path)?)
    }

    /// Whether this describes simulated data.
    pub fn is_artificial(&self) -> bool {
        self.telescope == ARTIFICIAL
    }

    /// The epoch.
    pub fn mjd(&self) -> Mjd {
        Mjd::new(self.mjd_i, self.mjd_f)
    }

    /// Format the file as PRESTO's `writeinf` does.
    pub fn to_text(&self) -> Result<String> {
        let mut s = String::new();
        let mut broken = None;
        let mut line = |label: &str, value: &str| {
            if value.contains(['\r', '\n']) {
                broken = Some(label.to_string());
            }
            let _ = writeln!(s, " {label:<39}=  {value}");
        };
        let yn = if self.legacy_labels {
            "(1=yes, 0=no)"
        } else {
            "(1 yes, 0 no)"
        };
        let mhz = if self.legacy_labels { "Mhz" } else { "MHz" };
        line("Data file name without suffix", &self.filename);
        line("Telescope used", &self.telescope);
        if !self.is_artificial() {
            line("Instrument used", &self.instrument);
            line("Object being observed", &self.object);
            line("J2000 Right Ascension (hh:mm:ss.ssss)", &self.ra);
            line("J2000 Declination     (dd:mm:ss.ssss)", &self.dec);
            line("Data observed by", &self.observer);
            let mjd = Mjd {
                day: self.mjd_i,
                frac: self.mjd_f,
            };
            mjd.check("mjd_f")?;
            line("Epoch of observation (MJD)", &mjd.format(15));
            line(
                &format!("Barycentered?           {yn}"),
                if self.barycentered { "1" } else { "0" },
            );
        }
        line(
            "Number of bins in the time series",
            &format!("{:<11}", self.nsamples),
        );
        line("Width of each time series bin (sec)", &cfmt::g(self.dt, 15));
        line(
            &format!("Any breaks in the data? {yn}"),
            if self.onoff.is_empty() { "0" } else { "1" },
        );
        for (i, (on, off)) in self.onoff.iter().enumerate() {
            line(
                &format!("On/Off bin pair #{:3}", i + 1),
                &format!("{on:<11}, {off:<11}"),
            );
        }
        if !self.is_artificial() {
            let band = self
                .band
                .as_ref()
                .ok_or_else(|| Error::Missing("band".into()))?;
            line("Type of observation (EM band)", band.name());
            match band {
                Band::Radio {
                    beam_diameter,
                    dm,
                    freq,
                    bandwidth,
                    nchan,
                    chan_width,
                } => {
                    line("Beam diameter (arcsec)", &format!("{beam_diameter:.0}"));
                    line("Dispersion measure (cm-3 pc)", &cfmt::g(*dm, 12));
                    line(
                        &format!("Central freq of low channel ({mhz})"),
                        &cfmt::g(*freq, 12),
                    );
                    line(
                        &format!("Total bandwidth ({mhz})"),
                        &cfmt::g(*bandwidth, 12),
                    );
                    line("Number of channels", &nchan.to_string());
                    line(
                        &format!("Channel bandwidth ({mhz})"),
                        &cfmt::g(*chan_width, 12),
                    );
                }
                Band::HighEnergy {
                    fov,
                    energy,
                    energy_band,
                    ..
                } => {
                    line("Field-of-view diameter (arcsec)", &format!("{fov:.2}"));
                    line("Central energy (kev)", &format!("{energy:.1}"));
                    line("Energy bandpass (kev)", &format!("{energy_band:.1}"));
                }
                Band::Optical {
                    filter,
                    fov,
                    wavelength,
                    waveband,
                    ..
                } => {
                    line("Photometric filter used", filter);
                    line("Field-of-view diameter (arcsec)", &format!("{fov:.2}"));
                    line("Central wavelength (nm)", &format!("{wavelength:.1}"));
                    line("Bandpass (nm)", &format!("{waveband:.1}"));
                }
            }
        }
        line("Data analyzed by", &self.analyst);
        if let Some(label) = broken {
            return Err(Error::value(label, "has a line break"));
        }
        let _ = write!(s, " {NOTES}\n    {}\n\n", self.notes);
        Ok(if self.crlf {
            s.replace('\n', "\r\n")
        } else {
            s
        })
    }

    /// Encode the file.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.to_text()?.into_bytes())
    }

    /// Write the file.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_file(path.as_ref(), &self.to_bytes()?)
    }
}
