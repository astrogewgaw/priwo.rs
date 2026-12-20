//! Conformance with the Python and C++ priwo.
//!
//! Every file in the shared test data (the Python priwo's `tests/data`) has
//! an expected-values file in `tests/data/expected`, written in terms of the
//! Python priwo's dictionary keys. This test builds the same record from the
//! Rust types, compares the two, and checks that every file round-trips byte
//! for byte.

mod common;

use std::fs;
use std::path::Path;

use ndarray::{ArrayBase, Data, Dimension};
use priwo::presto::{Band, Bestprof, Dat, Fft, Inf, Pfd};
use priwo::sigproc::{Filterbank, SigprocHeader, TimeSeries};
use priwo::timing::{ParFile, ParLine, Polycos, Residuals, TimFile, TimFormat, TimLine, Toa};
use priwo::{DynArray1, DynArray2, Endian};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

/// TOA files longer than this are summarised rather than listed in full.
const MAX_LISTED_TOAS: usize = 100;

fn data_dir() -> std::path::PathBuf {
    common::data("test.fil").parent().unwrap().to_path_buf()
}

/// Little-endian bytes of one sample, for hashing.
trait Sample: Copy {
    fn le(self, out: &mut Vec<u8>);
    fn json(self) -> Value;
}

macro_rules! sample {
    ($($t:ty),*) => {$(
        impl Sample for $t {
            fn le(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn json(self) -> Value {
                json!(self)
            }
        }
    )*};
}
sample!(u8, i8, u16, i16);

impl Sample for f32 {
    fn le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn json(self) -> Value {
        json!(f64::from(self))
    }
}

impl Sample for f64 {
    fn le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn json(self) -> Value {
        json!(self)
    }
}

/// Describes samples given in file order: dtype, shape, hash, first values.
fn describe<T: Sample>(dtype: &str, shape: &[usize], samples: impl Iterator<Item = T>) -> Value {
    let mut bytes = Vec::new();
    let mut first = Vec::new();
    for (i, s) in samples.enumerate() {
        if i < 4 {
            first.push(s.json());
        }
        s.le(&mut bytes);
    }
    json!({
        "dtype": dtype,
        "shape": shape,
        "sha256": format!("{:x}", Sha256::digest(&bytes)),
        "first": first,
    })
}

fn array<S, D, T>(dtype: &str, a: &ArrayBase<S, D>) -> Value
where
    S: Data<Elem = T>,
    D: Dimension,
    T: Sample,
{
    describe(dtype, a.shape(), a.iter().copied())
}

fn dyn2(a: &DynArray2) -> Value {
    // (nchans, nsamples), hashed in file order (sample-major).
    match a {
        DynArray2::U8(x) => describe("uint8", x.shape(), x.t().iter().copied()),
        DynArray2::I8(x) => describe("int8", x.shape(), x.t().iter().copied()),
        DynArray2::U16(x) => describe("uint16", x.shape(), x.t().iter().copied()),
        DynArray2::I16(x) => describe("int16", x.shape(), x.t().iter().copied()),
        DynArray2::F32(x) => describe("float32", x.shape(), x.t().iter().copied()),
        DynArray2::F64(x) => describe("float64", x.shape(), x.t().iter().copied()),
    }
}

fn dyn1(a: &DynArray1) -> Value {
    match a {
        DynArray1::U8(x) => array("uint8", x),
        DynArray1::I8(x) => array("int8", x),
        DynArray1::U16(x) => array("uint16", x),
        DynArray1::I16(x) => array("int16", x),
        DynArray1::F32(x) => array("float32", x),
        DynArray1::F64(x) => array("float64", x),
    }
}

fn endian(e: Endian) -> &'static str {
    match e {
        Endian::Little => "little",
        Endian::Big => "big",
    }
}

fn header(h: &SigprocHeader, size: usize) -> Value {
    let mut m = Map::new();
    macro_rules! put {
        ($($f:ident),*) => {$(
            if let Some(v) = &h.$f {
                m.insert(stringify!($f).into(), json!(v));
            }
        )*};
    }
    put!(
        filename,
        telescope_id,
        telescope,
        machine_id,
        machine,
        data_type,
        rawdatafile,
        source_name,
        barycentric,
        pulsarcentric,
        az_start,
        za_start,
        src_raj,
        src_dej,
        tstart,
        tsamp,
        nbits,
        nsamples,
        fch1,
        foff,
        fchannel,
        nchans,
        nifs,
        refdm,
        flux,
        period,
        nbeams,
        ibeam,
        hdrlen,
        pb,
        ecc,
        asini,
        orig_hdrlen,
        new_hdrlen,
        sampsize,
        bandwidth,
        fbottom,
        ftop,
        obs_date,
        obs_time,
        accel,
        nbins,
        npuls
    );
    if let Some(s) = h.signed {
        m.insert("signed".into(), json!(i32::from(s)));
    }
    if let Some(t) = &h.frequency_table {
        m.insert("frequency_table".into(), json!(t));
    }
    m.insert("endian".into(), json!(endian(h.endian)));
    m.insert("size".into(), json!(size));
    Value::Object(m)
}

fn sigproc(path: &Path, fil: bool) -> (Value, Vec<u8>) {
    let raw = fs::read(path).unwrap();
    let (h, size) = SigprocHeader::parse(&raw).unwrap();
    if fil {
        let f = Filterbank::from_bytes(&raw).unwrap();
        let v = json!({"header": header(&h, size), "data": dyn2(&f.data)});
        (v, f.to_bytes().unwrap())
    } else {
        let t = TimeSeries::from_bytes(&raw).unwrap();
        let v = json!({"header": header(&h, size), "data": dyn1(&t.data)});
        (v, t.to_bytes().unwrap())
    }
}

fn inf_values(inf: &Inf) -> Value {
    let mut m = Map::new();
    m.insert("filename".into(), json!(inf.filename));
    m.insert("telescope".into(), json!(inf.telescope));
    if !inf.is_artificial() {
        m.insert("instrument".into(), json!(inf.instrument));
        m.insert("object".into(), json!(inf.object));
        m.insert("ra".into(), json!(inf.ra));
        m.insert("dec".into(), json!(inf.dec));
        m.insert("observer".into(), json!(inf.observer));
        m.insert("mjdi".into(), json!(inf.mjd_i));
        m.insert("mjdf".into(), json!(inf.mjd_f));
        m.insert("barycentered".into(), json!(inf.barycentered));
    }
    m.insert("nsamples".into(), json!(inf.nsamples));
    m.insert("samptime".into(), json!(inf.dt));
    if let Some(band) = &inf.band {
        m.insert("emband".into(), json!(band.name()));
        match band {
            Band::Radio {
                beam_diameter,
                dm,
                freq,
                bandwidth,
                nchan,
                chan_width,
            } => {
                m.insert("beamdiam".into(), json!(beam_diameter));
                m.insert("dm".into(), json!(dm));
                m.insert("cfreq".into(), json!(freq));
                m.insert("bw".into(), json!(bandwidth));
                m.insert("nchannels".into(), json!(nchan));
                m.insert("chanwidth".into(), json!(chan_width));
            }
            Band::HighEnergy {
                fov,
                energy,
                energy_band,
                ..
            } => {
                m.insert("fov".into(), json!(fov));
                m.insert("cE".into(), json!(energy));
                m.insert("bpE".into(), json!(energy_band));
            }
            Band::Optical {
                filter,
                fov,
                wavelength,
                waveband,
                ..
            } => {
                m.insert("filter".into(), json!(filter));
                m.insert("fov".into(), json!(fov));
                m.insert("cwaveln".into(), json!(wavelength));
                m.insert("bandpass".into(), json!(waveband));
            }
        }
    }
    m.insert("analyst".into(), json!(inf.analyst));
    let onoffs: Vec<Value> = inf.onoff.iter().map(|(a, b)| json!([a, b])).collect();
    m.insert("onoffs".into(), json!(onoffs));
    m.insert("notes".into(), json!(inf.notes));
    m.insert("legacy_labels".into(), json!(inf.legacy_labels));
    m.insert("crlf".into(), json!(inf.crlf));
    Value::Object(m)
}

fn position(p: &priwo::presto::Position, fold: bool) -> Value {
    let names = if fold {
        ["f", "fd", "fdd"]
    } else {
        ["p", "pd", "pdd"]
    };
    json!({
        "power": f64::from(p.power),
        names[0]: p.p1,
        names[1]: p.p2,
        names[2]: p.p3,
    })
}

fn pfd(p: &Pfd) -> Value {
    let (npart, nsub, nbins) = p.profs.dim();
    let o = &p.orbit;
    json!({
        "ndms": p.dms.len(), "nperiods": p.periods.len(), "npdots": p.pdots.len(),
        "nsub": nsub, "npart": npart, "nbins": nbins, "nchan": p.nchan,
        "pstep": p.pstep, "pdstep": p.pdstep, "dmstep": p.dmstep,
        "ndmfact": p.ndmfact, "npfact": p.npfact,
        "filename": p.filename, "candname": p.candname, "telescope": p.telescope,
        "pgdev": p.pgdev, "ra": p.ra, "dec": p.dec,
        "tsamp": p.dt, "startT": p.start_t, "endT": p.end_t, "tepoch": p.tepoch,
        "bepoch": p.bepoch, "avgvoverc": p.avgvoverc, "lofreq": p.lofreq,
        "chanwid": p.chan_wid, "bestdm": p.bestdm,
        "topo": position(&p.topo, false), "bary": position(&p.bary, false),
        "fold": position(&p.fold, true),
        "orbital": {"p": o.p, "e": o.e, "x": o.x, "w": o.w, "t": o.t, "pd": o.pd, "wd": o.wd},
        "dms": array("float64", &p.dms), "periods": array("float64", &p.periods),
        "pdots": array("float64", &p.pdots), "profs": array("float64", &p.profs),
        "stats": array("float64", &p.stats), "endian": endian(p.endian),
    })
}

fn tim_format(f: TimFormat) -> &'static str {
    match f {
        TimFormat::Tempo2 => "tempo2",
        TimFormat::Princeton => "princeton",
        TimFormat::Parkes => "parkes",
        TimFormat::Itoa => "itoa",
    }
}

fn toa(t: &Toa) -> Value {
    let flags: Vec<Value> = t.flags.iter().map(|(k, v)| json!([k, v])).collect();
    json!({
        "format": tim_format(t.format), "name": t.name, "freq": t.freq,
        "toamjdi": t.mjd.day, "toamjdf": t.mjd.frac, "toaerr": t.error, "obs": t.site,
        "dm": t.dm_offset, "phase": t.phase_offset, "decimals": t.mjd_decimals,
        "flags": flags,
    })
}

fn toas(tim: &TimFile) -> Value {
    let mut others = Vec::new();
    for (i, l) in tim.lines.iter().enumerate() {
        let (kind, text) = match l {
            TimLine::Toa(_) => continue,
            TimLine::Command(s) => ("command", s),
            TimLine::Comment(s) => ("comment", s),
            TimLine::Blank(s) => ("blank", s),
        };
        others.push(json!([i, kind, text]));
    }
    let found: Vec<&Toa> = tim.toas().collect();
    let mut v = json!({
        "nlines": tim.lines.len(), "crlf": tim.style.crlf,
        "final_newline": tim.style.final_newline, "others": others, "ntoas": found.len(),
    });
    if found.len() <= MAX_LISTED_TOAS {
        v["toas"] = json!(found.iter().map(|t| toa(t)).collect::<Vec<_>>());
    } else {
        let sum = |f: &dyn Fn(&Toa) -> f64| found.iter().fold(0.0, |acc, t| acc + f(t));
        v["first"] = json!(found[..3].iter().map(|t| toa(t)).collect::<Vec<_>>());
        v["last"] = json!(
            found[found.len() - 3..]
                .iter()
                .map(|t| toa(t))
                .collect::<Vec<_>>()
        );
        v["sums"] = json!({
            "freq": sum(&|t| t.freq), "toaerr": sum(&|t| t.error),
            "toamjdi": sum(&|t| t.mjd.day as f64), "toamjdf": sum(&|t| t.mjd.frac),
        });
    }
    v
}

fn par(p: &ParFile) -> Value {
    let lines: Vec<Value> = p
        .lines
        .iter()
        .map(|l| match l {
            ParLine::Param(q) => json!({
                "kind": "param", "name": q.name, "selector": q.selector, "value": q.value,
                "fit": q.fit, "err": q.err, "extra": q.extra,
            }),
            ParLine::Comment(s) => json!({"kind": "comment", "text": s}),
            ParLine::Blank(s) => json!({"kind": "blank", "text": s}),
        })
        .collect();
    json!({"lines": lines, "crlf": p.style.crlf, "final_newline": p.style.final_newline})
}

fn polycos(p: &Polycos) -> Value {
    let blocks: Vec<Value> = p
        .blocks
        .iter()
        .map(|b| {
            json!({
                "psr": b.psr, "date": b.date, "utc": b.utc, "tmidi": b.tmid.day,
                "tmidf": b.tmid.frac, "dm": b.dm, "doppler": b.doppler, "log10rms": b.log10rms,
                "refphzi": b.rphase_int, "refphzf": b.rphase_frac, "f0": b.f0, "obs": b.site,
                "dataspan": b.span, "obsfreq": b.freq, "binphz": b.binary_phase,
                "binfreq": b.binary_freq, "coeffs": b.coeffs,
            })
        })
        .collect();
    json!({"crlf": p.style.crlf, "final_newline": p.style.final_newline, "blocks": blocks})
}

fn residuals(r: &Residuals) -> Value {
    let unc = r.uncertainty.mapv(|u| u * 1e-6);
    let cols = [
        ("barytoas", &r.bary_toa),
        ("postfitphz", &r.postfit_phase),
        ("postfittime", &r.postfit_sec),
        ("orbitphz", &r.orbital_phase),
        ("baryfreq", &r.bary_freq),
        ("weight", &r.weight),
        ("uncertainty", &unc),
        ("prefitphz", &r.prefit_phase),
        ("ddm", &r.ddm),
    ];
    let mut first = Map::new();
    let mut sums = Map::new();
    for (k, c) in cols {
        first.insert(k.into(), json!(c[0]));
        sums.insert(k.into(), json!(c.iter().fold(0.0, |a, v| a + v)));
    }
    json!({
        "endian": endian(r.endian), "markersize": r.marker_size, "ntoas": r.ntoas(),
        "first": first, "sums": sums,
    })
}

/// The Rust record for a test file, and the bytes priwo writes for it.
fn record(path: &Path, format: &str) -> (Value, Vec<u8>) {
    let raw = fs::read(path).unwrap();
    match format {
        "sigproc.fil" => sigproc(path, true),
        "sigproc.tim" => sigproc(path, false),
        "presto.inf" => {
            let inf = Inf::from_bytes(&raw).unwrap();
            (inf_values(&inf), inf.to_bytes().unwrap())
        }
        "presto.dat" => {
            let d = Dat::read(path).unwrap();
            let v = json!({"nsamples": d.inf.nsamples, "data": array("float32", &d.data)});
            (v, d.to_bytes().unwrap())
        }
        "presto.fft" => {
            let f = Fft::read(path).unwrap();
            let flat = f.data.iter().flat_map(|c| [c.re, c.im]);
            let mut v = describe("complex64", f.data.shape(), flat);
            // "first" holds the first 4 complex values as (re, im) pairs.
            let pairs: Vec<Value> = f
                .data
                .iter()
                .take(4)
                .flat_map(|c| [json!(f64::from(c.re)), json!(f64::from(c.im))])
                .collect();
            v["first"] = json!(pairs);
            (
                json!({"nsamples": f.inf.nsamples, "data": v}),
                f.to_bytes().unwrap(),
            )
        }
        "presto.pfd" => {
            let p = Pfd::from_bytes(&raw).unwrap();
            (pfd(&p), p.to_bytes().unwrap())
        }
        "presto.bestprof" => {
            let b = Bestprof::from_bytes(&raw).unwrap();
            let header: Vec<Value> = b
                .header
                .iter()
                .map(|e| json!([e.key, e.sep.to_string(), e.value]))
                .collect();
            let v =
                json!({"header": header, "crlf": b.crlf, "profile": array("float64", &b.profile)});
            (v, b.to_bytes())
        }
        "timing.par" => {
            let p = ParFile::from_bytes(&raw).unwrap();
            (par(&p), p.to_bytes())
        }
        "timing.toas" => {
            let t = TimFile::from_bytes(&raw).unwrap();
            (toas(&t), t.to_bytes().unwrap())
        }
        "timing.polycos" => {
            let p = Polycos::from_bytes(&raw).unwrap();
            (polycos(&p), p.to_bytes().unwrap())
        }
        "timing.residuals" => {
            let r = Residuals::from_bytes(&raw).unwrap();
            (residuals(&r), r.to_bytes().unwrap())
        }
        other => panic!("unknown format {other}"),
    }
}

/// Compares JSON values; objects regardless of key order, numbers by value.
fn same(a: &Value, b: &Value, at: &str) -> Result<(), String> {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let mut kx: Vec<_> = x.keys().collect();
            let mut ky: Vec<_> = y.keys().collect();
            kx.sort();
            ky.sort();
            if kx != ky {
                return Err(format!("{at}: keys {kx:?} != {ky:?}"));
            }
            for k in x.keys() {
                same(&x[k], &y[k], &format!("{at}.{k}"))?;
            }
            Ok(())
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return Err(format!("{at}: length {} != {}", x.len(), y.len()));
            }
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                same(p, q, &format!("{at}[{i}]"))?;
            }
            Ok(())
        }
        (Value::Number(x), Value::Number(y)) => {
            let ints = (x.is_f64(), y.is_f64()) == (false, false);
            let equal = if ints {
                x == y
            } else {
                let (p, q) = (x.as_f64().unwrap(), y.as_f64().unwrap());
                p == q || (p.is_nan() && q.is_nan())
            };
            if equal && x.is_f64() == y.is_f64() {
                Ok(())
            } else {
                Err(format!("{at}: {x} != {y}"))
            }
        }
        _ if a == b => Ok(()),
        _ => Err(format!("{at}: {a} != {b}")),
    }
}

#[test]
fn every_file_matches_its_expected_values() {
    let dir = data_dir();
    let mut failures = Vec::new();
    let mut names: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .map(|e| e.file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert!(!names.is_empty());
    for name in &names {
        let text = fs::read_to_string(dir.join("expected").join(format!("{name}.json")))
            .unwrap_or_else(|_| panic!("no expected values for {name}"));
        let expected: Value = serde_json::from_str(&text).unwrap();
        let format = expected["format"].as_str().unwrap();
        let (actual, bytes) = record(&dir.join(name), format);
        if let Err(e) = same(&expected["values"], &actual, name) {
            failures.push(e);
        }
        if bytes != fs::read(dir.join(name)).unwrap() {
            failures.push(format!("{name}: not byte-identical when written back"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
