mod common;

use common::local_data;
use ndarray::Array4;
use priwo::fits::{Card, FitsFile, Hdu, Header, Value};
use priwo::psrfits::{PsrFits, SearchData};
use priwo::{Error, Mjd};

fn card(key: &str, v: impl Into<Value>) -> Card {
    Card::new(key, &v.into(), None).unwrap()
}

/// Build a small PSRFITS file with a SUBINT table of the given columns.
fn build(mode: &str, nsub: usize, cols: &[(&str, String)], extra: &[(&str, Value)]) -> PsrFits {
    let primary = Header {
        cards: vec![
            card("SIMPLE", true),
            card("BITPIX", 8i64),
            card("NAXIS", 0i64),
            card("EXTEND", true),
            card("FITSTYPE", "PSRFITS"),
            card("OBS_MODE", mode),
            card("STT_IMJD", 58000i64),
            card("STT_SMJD", 43200i64),
            card("STT_OFFS", 0.25f64),
            Card::from_text("HISTORY made by priwo's tests").unwrap(),
        ],
    };
    let width = |f: &str| -> usize {
        let i = f.find(|c: char| !c.is_ascii_digit()).unwrap();
        let n: usize = if i == 0 { 1 } else { f[..i].parse().unwrap() };
        n * match &f[i..] {
            "B" => 1,
            "I" => 2,
            "E" => 4,
            "D" => 8,
            _ => unreachable!(),
        }
    };
    let rowlen: usize = cols.iter().map(|(_, f)| width(f)).sum();
    let mut sub = vec![
        card("XTENSION", "BINTABLE"),
        card("BITPIX", 8i64),
        card("NAXIS", 2i64),
        card("NAXIS1", rowlen as i64),
        card("NAXIS2", nsub as i64),
        card("PCOUNT", 0i64),
        card("GCOUNT", 1i64),
        card("TFIELDS", cols.len() as i64),
    ];
    for (i, (name, form)) in cols.iter().enumerate() {
        sub.push(card(&format!("TTYPE{}", i + 1), *name));
        sub.push(card(&format!("TFORM{}", i + 1), form.as_str()));
    }
    sub.push(card("EXTNAME", "SUBINT"));
    for (k, v) in extra {
        sub.push(card(k, v.clone()));
    }
    let fits = FitsFile {
        hdus: vec![
            Hdu {
                header: primary,
                data: vec![],
            },
            Hdu {
                header: Header { cards: sub },
                data: vec![0; rowlen * nsub],
            },
        ],
        trailing: vec![],
    };
    PsrFits::new(fits).unwrap()
}

fn search(nbits: usize) -> PsrFits {
    let (nsub, nsblk, npol, nchan) = (3, 8, 2, 4);
    let ty = match nbits {
        16 => "I",
        32 => "E",
        _ => "B",
    };
    let n = nsblk * npol * nchan;
    let repeat = if nbits < 8 { n * nbits / 8 } else { n };
    build(
        "SEARCH",
        nsub,
        &[
            ("TSUBINT", "1D".into()),
            ("OFFS_SUB", "1D".into()),
            ("DAT_FREQ", format!("{nchan}D")),
            ("DAT_WTS", format!("{nchan}E")),
            ("DAT_OFFS", format!("{}E", nchan * npol)),
            ("DAT_SCL", format!("{}E", nchan * npol)),
            ("DATA", format!("{repeat}{ty}")),
        ],
        &[
            ("NBITS", Value::Int(nbits as i64)),
            ("NSBLK", Value::Int(nsblk as i64)),
            ("NPOL", Value::Int(npol as i64)),
            ("NCHAN", Value::Int(nchan as i64)),
            ("TBIN", Value::Float(6.4e-5)),
        ],
    )
}

#[test]
fn search_mode_all_bit_depths() {
    for nbits in [1usize, 2, 4, 8, 16, 32] {
        let mut p = search(nbits);
        let dim = (3, 8, 2, 4);
        let max = if nbits >= 8 { 255 } else { (1 << nbits) - 1 };
        let data = match nbits {
            16 => SearchData::I16(Array4::from_shape_fn(dim, |(a, b, c, d)| {
                (a * 1000 + b * 100 + c * 10 + d) as i16 - 500
            })),
            32 => SearchData::F32(Array4::from_shape_fn(dim, |(a, b, c, d)| {
                (a + b + c + d) as f32 * 0.5
            })),
            _ => SearchData::U8(Array4::from_shape_fn(dim, |(a, b, c, d)| {
                ((a * 7 + b * 5 + c * 3 + d) % (max + 1)) as u8
            })),
        };
        p.set_search_data(&data).unwrap();
        let bytes = p.to_bytes().unwrap();
        assert_eq!(bytes.len() % 2880, 0);
        let back = PsrFits::from_bytes(&bytes).unwrap();
        assert_eq!(back.search_data().unwrap(), data, "nbits = {nbits}");
        assert_eq!(back.to_bytes().unwrap(), bytes, "nbits = {nbits}");
        assert!(back.is_search());
        assert_eq!(back.nbits().unwrap(), nbits);
    }
}

#[test]
fn search_mode_bit_order() {
    // PSRFITS puts the first sample in the most significant bits.
    let mut p = search(4);
    let mut d = Array4::<u8>::zeros((3, 8, 2, 4));
    d[[0, 0, 0, 0]] = 0xA;
    d[[0, 0, 0, 1]] = 0x3;
    p.set_search_data(&SearchData::U8(d)).unwrap();
    let raw = p.subint().unwrap().column_bytes("DATA").unwrap()[0][0];
    assert_eq!(raw, 0xA3);
}

#[test]
fn metadata_and_columns() {
    let mut p = search(8);
    assert_eq!(p.obs_mode().as_deref(), Some("SEARCH"));
    assert_eq!(
        p.start_mjd().unwrap(),
        Mjd::new(58000, (43200.0 + 0.25) / 86400.0)
    );
    assert_eq!((p.nsub().unwrap(), p.nchan().unwrap()), (3, 4));
    assert_eq!(p.tbin().unwrap(), 6.4e-5);
    let h = p.fits.hdu_mut("SUBINT").unwrap();
    let freqs: Vec<f64> = (0..12).map(|i| 1400.0 - (i % 4) as f64).collect();
    h.write_col("DAT_FREQ", &freqs).unwrap();
    h.write_col("TSUBINT", &[1.0f64, 1.0, 1.0]).unwrap();
    assert!(matches!(
        h.write_col("DAT_WTS", &[1.0f64; 12]),
        Err(Error::DType { .. })
    ));
    assert!(matches!(
        h.write_col("TSUBINT", &[1.0f64; 2]),
        Err(Error::Shape(_))
    ));
    let f = p.dat_freq().unwrap();
    assert_eq!(f.dim(), (3, 4));
    assert_eq!(f[[2, 3]], 1397.0);
    assert_eq!(p.tsubint().unwrap().sum(), 3.0);
    assert_eq!(p.dat_scl().unwrap().dim(), (3, 8));
    // History and other cards survive.
    let bytes = p.to_bytes().unwrap();
    let back = PsrFits::from_bytes(&bytes).unwrap();
    assert!(back.primary().cards.iter().any(|c| c.key() == "HISTORY"));
}

#[test]
fn fold_mode() {
    let (nsub, npol, nchan, nbin) = (2, 1, 3, 16);
    let mut p = build(
        "PSR",
        nsub,
        &[
            ("DAT_OFFS", format!("{}E", nchan * npol)),
            ("DAT_SCL", format!("{}E", nchan * npol)),
            ("DATA", format!("{}I", nbin * nchan * npol)),
        ],
        &[
            ("NBIN", Value::Int(nbin as i64)),
            ("NPOL", Value::Int(npol as i64)),
            ("NCHAN", Value::Int(nchan as i64)),
            ("NBITS", Value::Int(1)),
        ],
    );
    let data = Array4::from_shape_fn((nsub, npol, nchan, nbin), |(s, _, c, b)| {
        (s * 100 + c * 20 + b) as i16
    });
    p.set_fold_data(&data).unwrap();
    let h = p.fits.hdu_mut("SUBINT").unwrap();
    h.write_col("DAT_SCL", &[2.0f32; 6]).unwrap();
    h.write_col("DAT_OFFS", &[0.5f32, 1.0, 1.5, 0.5, 1.0, 1.5])
        .unwrap();
    let back = PsrFits::from_bytes(&p.to_bytes().unwrap()).unwrap();
    assert_eq!(back.fold_data().unwrap(), data);
    let s = back.fold_scaled().unwrap();
    assert_eq!(s[[1, 0, 2, 5]], (100 + 40 + 5) as f32 * 2.0 + 1.5);
    assert!(!back.is_search());
    assert!(matches!(
        p.set_fold_data(&Array4::zeros((1, 1, 1, 1))),
        Err(Error::Shape(_))
    ));
}

#[test]
fn errors() {
    assert!(matches!(
        PsrFits::from_bytes(b"not a fits file"),
        Err(Error::BadMagic(_))
    ));
    let bytes = search(8).to_bytes().unwrap();
    assert!(PsrFits::from_bytes(&bytes[..bytes.len() - 2880]).is_err());
    let mut p = search(8);
    p.fits.hdus[1].data.pop();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("x.fits");
    assert!(matches!(p.write(&out), Err(Error::Shape(_))));
    assert!(!out.exists());
    let p = search(2);
    assert!(matches!(
        p.clone()
            .set_search_data(&SearchData::F32(Array4::zeros((3, 8, 2, 4)))),
        Err(Error::DType { .. })
    ));
}

/// Byte-exact round-trip of a real FITS file, if one is given in
/// `PRIWO_FITS_SAMPLE` (any FITS file, PSRFITS or not).
#[test]
fn real_file_round_trip() {
    let Some(path) = std::env::var_os("PRIWO_FITS_SAMPLE") else {
        eprintln!("PRIWO_FITS_SAMPLE not set; skipping");
        return;
    };
    let raw = std::fs::read(path).unwrap();
    let f = FitsFile::from_bytes(&raw).unwrap();
    assert_eq!(f.to_bytes().unwrap(), raw);
    for h in f.hdus.iter().filter(|h| h.is_bintable()) {
        for c in h.columns().unwrap() {
            assert_eq!(h.column_bytes(&c.name).unwrap().len(), h.nrows());
        }
    }
}

/// A real Parkes observation (see tests/data/README.md). The expected sums
/// were computed independently with cfitsio, unpacking the 4-bit samples
/// most-significant-bits first.
#[test]
fn real_parkes_search_mode() {
    let raw = std::fs::read(local_data("parkes_4bit.sf")).unwrap();
    let p = PsrFits::from_bytes(&raw).unwrap();
    assert_eq!(p.to_bytes().unwrap(), raw);

    let names: Vec<_> = p.fits.hdus.iter().map(|h| h.name()).collect();
    assert_eq!(names, [None, Some("HISTORY".into()), Some("SUBINT".into())]);
    assert!(p.is_search());
    assert_eq!(p.start_mjd().unwrap().day, 58543);
    assert_eq!(p.primary().str("TELESCOP").as_deref(), Some("Parkes"));
    assert_eq!(
        (
            p.nsub().unwrap(),
            p.nsblk().unwrap(),
            p.npol().unwrap(),
            p.nchan().unwrap()
        ),
        (2, 2048, 4, 416)
    );
    assert_eq!((p.nbits().unwrap(), p.tbin().unwrap()), (4, 0.000512));
    let f = p.dat_freq().unwrap();
    assert_eq!((f[[0, 0]], f[[0, 415]]), (4028.0, 708.0));

    let SearchData::U8(d) = p.search_data().unwrap() else {
        panic!("4-bit data should unpack to u8")
    };
    assert_eq!(d.len(), 6_815_744);
    let sum: u64 = d.iter().map(|&v| u64::from(v)).sum();
    let weighted: u64 = d
        .iter()
        .enumerate()
        .map(|(i, &v)| u64::from(v) * (i as u64 % 97))
        .sum();
    assert_eq!((sum, weighted), (51_109_454, 2_453_079_961));
    assert_eq!(d.iter().max(), Some(&15));

    // Writing the samples back reproduces the file.
    let mut q = p.clone();
    q.set_search_data(&SearchData::U8(d)).unwrap();
    assert_eq!(q.to_bytes().unwrap(), raw);
}

/// A real fold-mode file written by PSRCHIVE (see tests/data/README.md). The
/// expected values were computed independently with cfitsio.
#[test]
fn real_fold_mode_profile() {
    let raw = std::fs::read(local_data("B1855+09.L-wide.PUPPI.11y.x.sum.sm")).unwrap();
    let p = PsrFits::from_bytes(&raw).unwrap();
    assert_eq!(p.to_bytes().unwrap(), raw);

    assert!(!p.is_search());
    assert_eq!(p.obs_mode().as_deref(), Some("PSR"));
    assert_eq!(p.primary().str("SRC_NAME").as_deref(), Some("B1855+09"));
    assert_eq!(p.primary().str("BACKEND").as_deref(), Some("PUPPI"));
    assert!(p.fits.hdu("HISTORY").is_some() && p.fits.hdu("POLYCO").is_some());
    assert_eq!(p.start_mjd().unwrap().day, 56374);
    assert_eq!(
        (
            p.nsub().unwrap(),
            p.npol().unwrap(),
            p.nchan().unwrap(),
            p.nbin().unwrap()
        ),
        (1, 1, 1, 2048)
    );
    assert_eq!(p.dat_freq().unwrap()[[0, 0]], 1470.7490234375);

    let d = p.fold_data().unwrap();
    let sum: i64 = d.iter().map(|&v| i64::from(v)).sum();
    let weighted: i64 = d
        .iter()
        .enumerate()
        .map(|(i, &v)| i64::from(v) * (i as i64 % 97))
        .sum();
    assert_eq!((sum, weighted), (-25_603_953, -1_226_527_844));
    assert_eq!(
        (d.iter().min(), d.iter().max()),
        (Some(&-16383), Some(&16383))
    );

    let s = p.fold_scaled().unwrap();
    let total: f64 = s.iter().map(|&v| f64::from(v)).sum();
    assert!((total - 252_994.604759).abs() < 1e-3);
    let (peak, &value) = s.indexed_iter().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
    assert_eq!(peak, (0, 0, 0, 2025));
    assert!((value - 125.29791).abs() < 1e-4);

    // Writing the profile back reproduces the file.
    let mut q = p.clone();
    q.set_fold_data(&d).unwrap();
    assert_eq!(q.to_bytes().unwrap(), raw);
}

#[test]
fn damaged_files_are_errors() {
    let short = b"SIMPLE  =                    T";
    assert!(matches!(
        PsrFits::from_bytes(short),
        Err(Error::Truncated(_))
    ));
    assert!(PsrFits::new(FitsFile::default()).is_err());

    // Cut inside the SUBINT header, after its first block.
    let raw = std::fs::read(local_data("parkes_4bit.sf")).unwrap();
    let at = (0..raw.len())
        .step_by(2880)
        .rfind(|&i| raw[i..].starts_with(b"XTENSION"))
        .unwrap();
    assert!(matches!(
        PsrFits::from_bytes(&raw[..at + 2880]),
        Err(Error::Truncated(_))
    ));

    for (bitpix, naxis1, pcount) in [(64, 1i64 << 61, 0), (8, i64::MAX, 1), (i64::MIN, 1, 0)] {
        let h = Header {
            cards: vec![
                card("BITPIX", bitpix),
                card("NAXIS", 1i64),
                card("NAXIS1", naxis1),
                card("PCOUNT", pcount),
            ],
        };
        assert!(matches!(h.data_size(), Err(Error::Value { .. })));
    }

    let mut p = search(8);
    let h = p.fits.hdu_mut("SUBINT").unwrap();
    let n = h.column("DATA").unwrap().width * h.nrows();
    h.data.truncate(100);
    assert!(matches!(
        h.write_col_bytes("DATA", &vec![0; n]),
        Err(Error::Truncated(_))
    ));
}

#[test]
fn setting_a_value_shortens_the_old_comment() {
    let p = PsrFits::read(local_data("parkes_4bit.sf")).unwrap();
    let text = "A name of 24 characters.";
    for c in &p.primary().cards {
        if !matches!(c.value(), Some(Value::Str(_))) {
            continue;
        }
        let mut h = p.primary().clone();
        h.set(c.key(), text, None).unwrap();
        assert_eq!(h.str(c.key()).as_deref(), Some(text));
        let kept = h.card(c.key()).unwrap().comment().unwrap_or("");
        assert!(c.comment().unwrap_or("").starts_with(kept));
    }
    // A new comment, or a value, that does not fit is still an error.
    let mut h = p.primary().clone();
    assert!(h.set("OBSERVER", text, Some(&"x".repeat(60))).is_err());
    assert!(h.set("OBSERVER", "x".repeat(80), None).is_err());
}
