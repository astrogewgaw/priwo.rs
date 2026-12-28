mod common;

use std::fs;

use common::data;
use ndarray::Array1;
use priwo::timing::{ParFile, Polycos, Residuals, TimFile, TimFormat, TimLine, Toa};
use priwo::{Endian, Error, Mjd};

#[test]
fn par_round_trip_and_values() {
    let raw = fs::read_to_string(data("test.par")).unwrap();
    let par = ParFile::parse(&raw).unwrap();
    assert_eq!(par.to_text(), raw);

    // Precision is kept (Python priwo loses ~1 µs here).
    assert_eq!(
        par.mjd("TZRMJD").unwrap().format(14),
        "50025.82216446328543"
    );
    assert_eq!(par.str("F0"), Some("173.6879491745311270"));
    assert_eq!(par.f64("F1"), Some(-1.728577457548e-15));
    // TEMPO1 RA/DEC, letter-safe site codes, unknown keys are all kept.
    let ra = par.get("RAJ").unwrap();
    assert_eq!(ra.name, "RA");
    assert!(ra.is_fitted());
    assert_eq!(ra.err.as_deref(), Some("0.00000094"));
    assert!((par.ra_rad().unwrap() - 1.2097).abs() < 1e-3);
    assert!(par.dec_rad().unwrap() < 0.0);
    assert_eq!(par.str("TZRSITE"), Some("7"));
    assert_eq!(par.str("NPRNT"), Some("2"));
    assert_eq!(par.get("ECC").unwrap().name, "E");
}

#[test]
fn par_edit_keeps_other_lines() {
    let raw = fs::read_to_string(data("test.par")).unwrap();
    let mut par = ParFile::parse(&raw).unwrap();
    par.get_mut("DM").unwrap().value = "2.645".into();
    let out = par.to_text();
    let changed: Vec<_> = raw
        .lines()
        .zip(out.lines())
        .filter(|(a, b)| a != b)
        .collect();
    assert_eq!(changed.len(), 1);
    let back = ParFile::parse(&out).unwrap();
    assert_eq!(back.f64("DM"), Some(2.645));
    assert_eq!(back.get("DM").unwrap().err_f64(), Some(0.000105));
}

#[test]
fn tims_round_trip() {
    for (name, format, ntoa) in [
        ("toas_tempo2.tim", TimFormat::Tempo2, 12),
        ("toas_princeton.tim", TimFormat::Princeton, 62),
        // The same 5163 TOAs as NTOA in test.par.
        ("toas_parkes.tim", TimFormat::Parkes, 5163),
        ("toas_itoa.tim", TimFormat::Itoa, 62),
    ] {
        let raw = fs::read_to_string(data(name)).unwrap();
        let tim = TimFile::parse(&raw).unwrap();
        assert_eq!(tim.to_text().unwrap(), raw, "{name}");
        assert!(tim.toas().all(|t| t.format == format), "{name}");
        assert_eq!(tim.toas().count(), ntoa, "{name}");
    }
}

#[test]
fn tim_values() {
    let tim = TimFile::read(data("toas_tempo2.tim")).unwrap();
    let t = tim.toas().next().unwrap();
    assert_eq!(t.mjd.format(15), "53393.561383615118386");
    assert_eq!(t.error, 0.178);
    assert_eq!(t.site, "ao");
    assert_eq!(t.flag("fe"), Some("L-wide"));
    assert_eq!(t.flag("nch"), Some("1"));
    assert!(tim.lines.iter().any(|l| matches!(l, TimLine::Comment(_))));

    let tim = TimFile::read(data("toas_princeton.tim")).unwrap();
    assert!(tim.style.crlf);
    let t = tim.toas().next().unwrap();
    assert_eq!((t.site.as_str(), t.freq, t.error), ("1", 1949.609, 21.71));
    assert_eq!(t.mjd.format(13), "53478.2858714192189");

    let tim = TimFile::read(data("toas_parkes.tim")).unwrap();
    let t = tim.toas().next().unwrap();
    assert_eq!(t.name, "c940121_173431.FF   0  0");
    assert_eq!((t.freq, t.error, t.site.as_str()), (1522.369, 0.2, "7"));
    assert_eq!(t.phase_offset, Some(0.0));

    let tim = TimFile::read(data("toas_itoa.tim")).unwrap();
    let t = tim.toas().next().unwrap();
    assert_eq!((t.name.as_str(), t.site.as_str()), ("1748-2021", "GB"));
    assert_eq!((t.freq, t.error, t.dm_offset), (1949.609, 21.71, Some(0.0)));
    assert_eq!(t.mjd.format(13), "53478.2858714192289");
}

#[test]
fn tim_edits_reformat_and_reparse() {
    for name in [
        "toas_tempo2.tim",
        "toas_princeton.tim",
        "toas_parkes.tim",
        "toas_itoa.tim",
    ] {
        let mut tim = TimFile::read(data(name)).unwrap();
        for t in tim.toas_mut() {
            t.error += 1.0;
            t.mjd = Mjd::new(t.mjd.day, t.mjd.frac / 2.0);
        }
        let text = tim.to_text().unwrap();
        let back = TimFile::parse(&text).unwrap();
        let a: Vec<_> = tim.toas().collect();
        let b: Vec<_> = back.toas().collect();
        assert_eq!(a.len(), b.len(), "{name}");
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.format, y.format, "{name}");
            assert_eq!(x.site, y.site, "{name}");
            assert!((x.error - y.error).abs() < 0.01, "{name}");
            assert!((x.mjd.frac - y.mjd.frac).abs() < 1e-12, "{name}");
            assert_eq!(x.flags, y.flags, "{name}");
        }
    }
}

#[test]
fn tim_errors() {
    assert!(matches!(
        TimFile::parse("FORMAT 1\nfoo 1400 notanmjd 1.0 ao\n"),
        Err(Error::Parse { line: 2, .. })
    ));
    assert!(matches!(
        TimFile::parse("FORMAT 1\nfoo 1400 50000.1 1.0 ao -fe\n").map(|t| t.toas().count()),
        Ok(1)
    ));
    let mut tim = TimFile::read(data("toas_princeton.tim")).unwrap();
    tim.toas_mut().next().unwrap().site = "ao".into();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("x.tim");
    assert!(tim.write(&out).is_err());
    assert!(!out.exists());
}

#[test]
fn polycos_round_trip_and_values() {
    let raw = fs::read_to_string(data("test.polycos")).unwrap();
    let pc = Polycos::parse(&raw).unwrap();
    assert_eq!(pc.to_text().unwrap(), raw);
    let b = &pc.blocks[0];
    assert_eq!(b.coeffs.len(), 12);
    assert_eq!(b.site, "27");
    assert_eq!(b.tmid.format(11), "58678.20833333330");
    assert_eq!(b.binary_phase, Some(105.0));
    assert!(pc.blocks[1].binary_phase.is_none());
    assert!((b.doppler.unwrap() - 0.605e-4).abs() < 1e-12);
    // At tmid the phase is the reference phase plus the constant term.
    let (_, frac) = b.phase(b.tmid);
    let expect = (b.rphase_frac + b.coeffs[0]).rem_euclid(1.0);
    assert!((frac - expect).abs() < 1e-9);
    assert!((b.frequency(b.tmid) - (b.f0 + b.coeffs[1] / 60.0)).abs() < 1e-12);
    assert!(std::ptr::eq(pc.find(b.tmid).unwrap(), b));
}

#[test]
fn polycos_regenerate() {
    let raw = fs::read_to_string(data("test.polycos")).unwrap();
    let pc = Polycos::parse(&raw).unwrap();

    // Changing a block makes it be formatted afresh, in TEMPO's layout. With
    // the change undone, that layout reproduces the original file exactly.
    let mut same = pc.clone();
    for b in &mut same.blocks {
        b.dm += 1.0;
    }
    assert_ne!(same.to_text().unwrap(), raw);
    for b in &mut same.blocks {
        b.dm -= 1.0;
    }
    assert_eq!(same.to_text().unwrap(), raw);

    // A coefficient count that is not a multiple of 3 keeps every coefficient.
    let mut more = pc.clone();
    more.blocks[0].coeffs.push(1.0);
    let back = Polycos::parse(&more.to_text().unwrap()).unwrap();
    assert_eq!(back, more);
    assert_eq!(back.blocks[0].coeffs.len(), 13);
}

fn residuals(n: usize) -> Residuals {
    let col = |k: f64| Array1::from_iter((0..n).map(|i| k + i as f64));
    Residuals {
        bary_toa: col(50000.5),
        postfit_phase: col(0.01),
        postfit_sec: col(0.01) * 0.005,
        orbital_phase: col(0.0),
        bary_freq: col(1400.0),
        weight: col(1.0),
        uncertainty: col(10.0),
        prefit_phase: col(0.02),
        ddm: col(0.0),
        endian: Endian::Little,
        marker_size: 4,
    }
}

#[test]
fn residuals_round_trip() {
    for (endian, marker) in [
        (Endian::Little, 4),
        (Endian::Big, 4),
        (Endian::Little, 8),
        (Endian::Big, 8),
    ] {
        let mut r = residuals(5);
        r.endian = endian;
        r.marker_size = marker;
        let b = r.to_bytes().unwrap();
        assert_eq!(b.len(), 5 * (72 + 2 * marker));
        let back = Residuals::from_bytes(&b).unwrap();
        assert_eq!(back, r);
        assert_eq!(back.to_bytes().unwrap(), b);
    }
    let r = residuals(3);
    let pre = r.prefit_sec().unwrap();
    assert!((pre[0] - 0.02 * 0.005).abs() < 1e-15);
    let mut z = residuals(2);
    z.postfit_phase.fill(0.0);
    assert!(z.prefit_sec().is_none());
    let b = r.to_bytes().unwrap();
    assert!(Residuals::from_bytes(&b[..b.len() - 1]).is_err());
}

#[test]
fn format_1_is_always_tempo2() {
    let mut lines = vec!["a 1400.000 55000.123456789 1.0 ao".to_string()];
    for n in 1..40 {
        lines.push(format!(
            " {} 1400.000 55000.123456789 1.0 ao",
            "x".repeat(n)
        ));
    }
    for line in lines {
        let text = format!("FORMAT 1\nc a note\n{line}\n");
        let tim = TimFile::parse(&text).unwrap();
        assert!(matches!(tim.lines[1], TimLine::Comment(_)));
        let t = tim.toas().next().unwrap();
        assert_eq!(
            (t.format, t.freq, t.site.as_str()),
            (TimFormat::Tempo2, 1400.0, "ao"),
            "{line}"
        );
        assert_eq!(tim.to_text().unwrap(), text);
    }
}

fn first_toa(name: &str) -> Toa {
    let tim = TimFile::read(data(name)).unwrap();
    tim.toas().next().unwrap().clone()
}

#[test]
fn edited_toas_keep_their_values() {
    let tim = "FORMAT 1\na.ar 1400.12345678 55000.25 0.00012 ao\n";
    let mut tim = TimFile::parse(tim).unwrap();
    tim.toas_mut().next().unwrap().site = "gbt".into();
    assert_eq!(
        tim.to_text().unwrap(),
        "FORMAT 1\na.ar 1400.12345678 55000.25 0.00012 gbt\n"
    );
    let mut t = tim.toas().next().unwrap().clone();
    (t.freq, t.error) = (1400.0, 1.0);
    assert_eq!(t.to_line().unwrap(), "a.ar 1400.000000 55000.25 1.000 gbt");

    // Extra decimals are rounded, not cut.
    let mut t = first_toa("toas_itoa.tim");
    t.mjd = Mjd::new(55000, 0.12345678901239);
    t.mjd_decimals = 15;
    assert!(t.to_line().unwrap().contains("55000.1234567890124"));
}

#[test]
fn unwritable_toas_are_errors() {
    type Edit = fn(&mut Toa);
    let cases: [(&str, Edit); 13] = [
        ("toas_itoa.tim", |t| t.error = 1000.0),
        ("toas_itoa.tim", |t| t.dm_offset = Some(1000.0)),
        ("toas_itoa.tim", |t| t.freq = 1e7),
        ("toas_parkes.tim", |t| t.error = 100_000.0),
        ("toas_parkes.tim", |t| t.phase_offset = Some(100_000.0)),
        ("toas_princeton.tim", |t| t.error = 1e6),
        ("toas_princeton.tim", |t| t.freq = 100_000.0),
        ("toas_princeton.tim", |t| t.error = 0.004),
        ("toas_princeton.tim", |t| t.mjd.frac = 1.25),
        ("toas_tempo2.tim", |t| t.name = "a b".into()),
        ("toas_tempo2.tim", |t| t.site = "".into()),
        ("toas_tempo2.tim", |t| t.flags[0].1 = "".into()),
        ("toas_tempo2.tim", |t| t.flags[0].1 = "a b".into()),
    ];
    for (i, (name, edit)) in cases.into_iter().enumerate() {
        let mut t = first_toa(name);
        edit(&mut t);
        assert!(matches!(t.to_line(), Err(Error::Value { .. })), "case {i}");
    }
}

#[test]
fn unwritable_polycos_are_errors() {
    let mut pc = Polycos::read(data("test.polycos")).unwrap();
    pc.blocks[0].site = "arecibo".into();
    assert!(matches!(pc.to_text(), Err(Error::Value { .. })));
    pc.blocks[0].site = "gbt".into();
    assert!(pc.to_text().is_ok());
    pc.blocks[0].rphase_frac = 1.5;
    assert!(matches!(pc.to_text(), Err(Error::Value { .. })));
}
