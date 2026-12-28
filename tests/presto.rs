mod common;

use std::fs;

use common::data;
use priwo::presto::{Band, Bestprof, Dat, Fft, Inf, Pfd};
use priwo::{Endian, Error};

#[test]
fn inf_round_trip() {
    for name in [
        "test.inf",
        "test_radio.inf",
        "test_radio_breaks.inf",
        "test_xray.inf",
    ] {
        let raw = fs::read_to_string(data(name)).unwrap();
        let inf = Inf::parse(&raw).unwrap();
        assert_eq!(inf.to_text().unwrap(), raw, "{name}");
    }
}

#[test]
fn inf_values() {
    let inf = Inf::read(data("test.inf")).unwrap();
    assert_eq!(inf.telescope, "GBT");
    assert_eq!(inf.mjd().format(15), "59313.309837974340741");
    assert_eq!(inf.nsamples, 131072);
    assert!(!inf.barycentered && inf.onoff.is_empty());
    let Some(Band::Radio { nchan, dm, .. }) = inf.band else {
        panic!()
    };
    assert_eq!((nchan, dm), (256, 112.3802));
    assert!(inf.notes.starts_with("Project ID unset"));

    let brk = Inf::read(data("test_radio_breaks.inf")).unwrap();
    assert_eq!(brk.onoff, [(0, 14), (15, 15)]);
    assert!(brk.barycentered);

    let x = Inf::read(data("test_xray.inf")).unwrap();
    assert!(x.legacy_labels);
    assert!(matches!(x.band, Some(Band::HighEnergy { energy, .. }) if energy == 1.0));
}

#[test]
fn inf_errors() {
    let raw = fs::read_to_string(data("test.inf")).unwrap();
    let bad = raw.replace("Number of channels    ", "Number of chanels     ");
    assert!(matches!(
        Inf::parse(&bad),
        Err(Error::Parse { .. }) | Err(Error::Missing(_))
    ));
    let bad = raw.replace(" Any additional notes:", "");
    assert!(matches!(Inf::parse(&bad), Err(Error::Missing(_))));
    let bad = raw.replace("=  112.3802", "=  lots");
    assert!(matches!(Inf::parse(&bad), Err(Error::Parse { .. })));
}

#[test]
fn dat_and_fft_round_trip() {
    let dir = tempfile::tempdir().unwrap();

    let dat = Dat::read(data("test.dat")).unwrap();
    assert_eq!(dat.data.len(), 131072);
    let out = dir.path().join("x.dat");
    dat.write(&out).unwrap();
    assert_eq!(fs::read(&out).unwrap(), fs::read(data("test.dat")).unwrap());
    assert_eq!(
        fs::read(dir.path().join("x.inf")).unwrap(),
        fs::read(data("test.inf")).unwrap()
    );

    let fft = Fft::read(data("test.fft")).unwrap();
    assert_eq!(fft.data.len(), 65536);
    let out = dir.path().join("y.fft");
    fft.write(&out).unwrap();
    assert_eq!(fs::read(&out).unwrap(), fs::read(data("test.fft")).unwrap());
}

#[test]
fn dat_size_mismatch() {
    let dir = tempfile::tempdir().unwrap();
    let mut dat = Dat::read(data("test.dat")).unwrap();
    dat.data = dat.data.slice(ndarray::s![..10]).to_owned();
    let out = dir.path().join("x.dat");
    assert!(matches!(dat.write(&out), Err(Error::Shape(_))));
    assert!(!out.exists() && !dir.path().join("x.inf").exists());

    let inf = Inf::read(data("test.inf")).unwrap();
    assert!(Dat::from_bytes(inf, &[0u8; 7]).is_err());
}

#[test]
fn pfd_round_trip() {
    let raw = fs::read(data("test.pfd")).unwrap();
    let pfd = Pfd::from_bytes(&raw).unwrap();
    assert_eq!(pfd.to_bytes().unwrap(), raw);
    assert_eq!(pfd.endian, Endian::Little);
    assert_eq!(pfd.stats.dim(), (pfd.npart(), pfd.nsub(), 7));
    assert!(pfd.fold.p1 > 0.0);
    assert!((pfd.fold_p() * pfd.fold.p1 - 1.0).abs() < 1e-12);
    // The stats hold the number of data points folded into each profile.
    assert!(pfd.stats[[0, 0, 0]] > 0.0);
}

#[test]
fn pfd_big_endian_and_errors() {
    let mut pfd = Pfd::read(data("test.pfd")).unwrap();
    pfd.endian = Endian::Big;
    let be = pfd.to_bytes().unwrap();
    let back = Pfd::from_bytes(&be).unwrap();
    assert_eq!(back.endian, Endian::Big);
    // Compare encodings: the stats contain NaNs, which never compare equal.
    let mut le = back.clone();
    le.endian = Endian::Little;
    assert_eq!(le.to_bytes().unwrap(), fs::read(data("test.pfd")).unwrap());

    let raw = fs::read(data("test.pfd")).unwrap();
    assert!(matches!(
        Pfd::from_bytes(&raw[..raw.len() - 8]),
        Err(Error::Truncated(_))
    ));

    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("x.pfd");
    pfd.ra = "00:00:00.000000000000".into();
    assert!(matches!(pfd.write(&out), Err(Error::Value { .. })));
    assert!(!out.exists());
}

#[test]
fn bestprof_round_trip_and_values() {
    let raw = fs::read_to_string(data("test.bestprof")).unwrap();
    let bp = Bestprof::parse(&raw).unwrap();
    assert_eq!(bp.to_text(), raw);
    assert_eq!(bp.nbins(), 128);
    assert_eq!(bp.number("Profile Bins"), Some(128.0));
    assert_eq!(bp.number("Data Folded"), Some(263664000.0));
    assert_eq!(bp.get("Prob(Noise)"), Some("0   (~112.9 sigma)"));
    assert_eq!(
        bp.header
            .iter()
            .find(|e| e.key == "Prob(Noise)")
            .unwrap()
            .sep,
        '<'
    );
    assert_eq!(bp.number("P_bary (ms)"), None);
    assert_eq!(
        bp.with_error("P_topo (ms)"),
        Some((5.85347537656615, 5.16e-08))
    );
    assert_eq!(bp.epoch_topo().unwrap().format(12), "58679.685665396297");
    assert_eq!(bp.epoch_bary(), None);
}

#[test]
fn bestprof_long_profiles_and_errors() {
    let raw = fs::read_to_string(data("test.bestprof")).unwrap();
    let mut bp = Bestprof::parse(&raw).unwrap();
    bp.profile = ndarray::Array1::linspace(0.0, 1.0, 2048);
    // The header still says 128 bins.
    assert!(matches!(
        Bestprof::parse(&bp.to_text()),
        Err(Error::Shape(_))
    ));
    let bins = bp.header.iter_mut().find(|e| e.key == "Profile Bins");
    bins.unwrap().value = "2048".into();
    let back = Bestprof::parse(&bp.to_text()).unwrap();
    assert_eq!(back.nbins(), 2048);

    let bad = raw.replace("  64  ", "  65  ");
    assert!(matches!(Bestprof::parse(&bad), Err(Error::Parse { .. })));
    let bad = raw.replace("######", "");
    assert!(Bestprof::parse(&bad).is_err());
}

#[test]
fn crlf_text_files_round_trip() {
    for name in ["test.inf", "test_xray.inf", "test_radio_breaks.inf"] {
        let crlf = fs::read_to_string(data(name))
            .unwrap()
            .replace('\n', "\r\n");
        let inf = Inf::parse(&crlf).unwrap();
        assert!(inf.crlf);
        assert_eq!(inf.to_text().unwrap(), crlf, "{name}");
        assert_eq!(
            inf,
            Inf::read(data(name))
                .map(|i| Inf { crlf: true, ..i })
                .unwrap()
        );
    }
    let crlf = fs::read_to_string(data("test.bestprof"))
        .unwrap()
        .replace('\n', "\r\n");
    let bp = Bestprof::parse(&crlf).unwrap();
    assert!(bp.crlf);
    assert_eq!(bp.to_text(), crlf);
    assert_eq!(bp.get("Candidate"), Some("PSR_1646-2142"));
}

#[test]
fn pfd_without_position() {
    // Older .pfd files have no RA/DEC strings: written and read back in that
    // layout when ra and dec are UNKNOWN.
    let mut pfd = Pfd::read(data("test.pfd")).unwrap();
    pfd.ra = priwo::presto::UNKNOWN.into();
    pfd.dec = priwo::presto::UNKNOWN.into();
    let old = pfd.to_bytes().unwrap();
    assert_eq!(old.len(), fs::read(data("test.pfd")).unwrap().len() - 32);
    let back = Pfd::from_bytes(&old).unwrap();
    assert_eq!(back.ra, "Unknown");
    assert_eq!(back.dt, pfd.dt);
    assert_eq!(back.profs, pfd.profs);
    assert_eq!(back.to_bytes().unwrap(), old);

    let mut bad = Pfd::read(data("test.pfd")).unwrap();
    bad.ra = "12h34m".into();
    assert!(matches!(bad.to_bytes(), Err(Error::Value { .. })));
}

#[test]
fn inf_epoch_and_line_breaks() {
    let good = Inf::read(data("test.inf")).unwrap();
    for frac in [1.25, -0.25, f64::NAN] {
        let mut inf = good.clone();
        inf.mjd_f = frac;
        assert!(matches!(inf.to_text(), Err(Error::Value { .. })), "{frac}");
    }
    // A fraction that rounds up to 1 carries into the day.
    let mut inf = good.clone();
    (inf.mjd_i, inf.mjd_f) = (55000, 1.0 - f64::EPSILON / 2.0);
    let back = Inf::parse(&inf.to_text().unwrap()).unwrap();
    assert_eq!((back.mjd_i, back.mjd_f), (55001, 0.0));

    for text in ["a\nb", "a\rb"] {
        let mut inf = good.clone();
        inf.object = text.into();
        assert!(matches!(inf.to_text(), Err(Error::Value { .. })));
    }
}

#[test]
fn pfd_huge_counts() {
    let mut pfd = Pfd::read(data("test.pfd")).unwrap();
    pfd.endian = Endian::Big;
    let mut raw = pfd.to_bytes().unwrap();
    // npart, nsub and proflen, whose product overflows 64 bits.
    for at in [12, 16, 20] {
        raw[at..at + 4].copy_from_slice(&(1i32 << 30).to_be_bytes());
    }
    assert!(matches!(Pfd::from_bytes(&raw), Err(Error::Value { .. })));
}

#[test]
fn failed_pair_leaves_both_files() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("x.dat");
    let dat = Dat::read(data("test.dat")).unwrap();
    dat.write(&out).unwrap();
    let inf = fs::read(dir.path().join("x.inf")).unwrap();

    // The .dat file cannot be written, so the .inf file must not change.
    let mut perms = fs::metadata(&out).unwrap().permissions();
    perms.set_readonly(true);
    fs::set_permissions(&out, perms.clone()).unwrap();
    if fs::OpenOptions::new().write(true).open(&out).is_err() {
        let mut other = dat.clone();
        other.inf.object = "Other".into();
        assert!(matches!(other.write(&out), Err(Error::Io(_))));
        assert_eq!(fs::read(dir.path().join("x.inf")).unwrap(), inf);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
    }
    #[allow(clippy::permissions_set_readonly_false)]
    perms.set_readonly(false);
    fs::set_permissions(&out, perms).unwrap();
}
