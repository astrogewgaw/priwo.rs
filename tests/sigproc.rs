mod common;

use std::fs;

use common::data;
use ndarray::{Array1, Array2};
use priwo::sigproc::{Filterbank, SigprocHeader, TimeSeries};
use priwo::{DType, DynArray1, DynArray2, Endian, Error};

#[test]
fn filterbanks_round_trip() {
    for (name, dtype) in [
        ("test.fil", DType::U8),
        ("test_1bit.fil", DType::U8),
        ("test_2bit.fil", DType::U8),
        ("test_4bit.fil", DType::U8),
        ("test_8bit.fil", DType::U8),
        ("test_16bit.fil", DType::U16),
        ("test_32bit.fil", DType::F32),
    ] {
        let raw = fs::read(data(name)).unwrap();
        let fil = Filterbank::from_bytes(&raw).unwrap();
        assert_eq!(fil.data.dtype(), dtype, "{name}");
        assert_eq!(fil.nchans() as i32, fil.header.nchans.unwrap(), "{name}");
        assert_eq!(fil.to_bytes().unwrap(), raw, "{name}");
    }
}

#[test]
fn filterbank_layout() {
    // test_8bit.fil and test_1bit.fil hold the same observation at different
    // bit depths; check shapes and that unpacking gives values in range.
    let f1 = Filterbank::read(data("test_1bit.fil")).unwrap();
    let f8 = Filterbank::read(data("test_8bit.fil")).unwrap();
    assert_eq!(f1.nchans(), 832);
    assert_eq!(f1.nchans(), f8.nchans());
    let DynArray2::U8(a) = &f1.data else { panic!() };
    assert!(a.iter().all(|&v| v <= 1));
    // Spectrum 0 is the first nchans samples in the file.
    let raw = fs::read(data("test_8bit.fil")).unwrap();
    let (_, at) = SigprocHeader::parse(&raw).unwrap();
    let DynArray2::U8(a) = &f8.data else { panic!() };
    assert_eq!(a[[1, 0]], raw[at + 1]);
    assert_eq!(a[[0, 1]], raw[at + 832]);
}

#[test]
fn time_series_round_trip() {
    for (name, dtype) in [
        ("test.tim", DType::F32),
        ("test_f32.tim", DType::F32),
        ("test_i8.tim", DType::I8),
        ("test_ui8.tim", DType::U8),
    ] {
        let raw = fs::read(data(name)).unwrap();
        let tim = TimeSeries::from_bytes(&raw).unwrap();
        assert_eq!(tim.data.dtype(), dtype, "{name}");
        assert_eq!(tim.to_bytes().unwrap(), raw, "{name}");
    }
}

#[test]
fn big_endian() {
    for name in ["test_16bit.fil", "test_32bit.fil", "test_1bit.fil"] {
        let mut fil = Filterbank::read(data(name)).unwrap();
        fil.header.endian = Endian::Big;
        let be = fil.to_bytes().unwrap();
        let back = Filterbank::from_bytes(&be).unwrap();
        assert_eq!(back.header.endian, Endian::Big);
        assert_eq!(back, fil, "{name}");
    }
    let mut tim = TimeSeries::read(data("test_i8.tim")).unwrap();
    tim.header.endian = Endian::Big;
    let back = TimeSeries::from_bytes(&tim.to_bytes().unwrap()).unwrap();
    assert_eq!(back, tim);
}

#[test]
fn header_only_read_and_derived_values() {
    let h = SigprocHeader::read(data("test_32bit.fil")).unwrap();
    assert_eq!(h.nbits, Some(32));
    assert_eq!(h.source_name.as_deref(), Some("J0534+2200"));
    let (hh, mm, _) = h.ra_hms().unwrap();
    assert_eq!((hh, mm), (5, 34));
    assert!(h.write_order().contains(&"tstart"));
}

#[test]
fn truncated_files_are_errors() {
    let raw = fs::read(data("test_8bit.fil")).unwrap();
    assert!(matches!(
        Filterbank::from_bytes(&raw[..raw.len() - 1]),
        Err(Error::Truncated(_))
    ));
    let raw = fs::read(data("test_f32.tim")).unwrap();
    assert!(matches!(
        TimeSeries::from_bytes(&raw[..raw.len() - 1]),
        Err(Error::Truncated(_))
    ));
}

#[test]
fn rejected_writes_leave_no_file() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("bad.fil");
    let mut fil = Filterbank::read(data("test.fil")).unwrap();

    // Wrong dtype.
    let nf = fil.nchans();
    fil.data = DynArray2::F32(Array2::zeros((nf, 10)));
    assert!(matches!(fil.write(&out), Err(Error::DType { .. })));
    // Wrong number of channels.
    fil.data = DynArray2::U8(Array2::zeros((nf + 1, 10)));
    assert!(matches!(fil.write(&out), Err(Error::Shape(_))));
    // No samples.
    fil.data = DynArray2::U8(Array2::zeros((nf, 0)));
    assert!(matches!(fil.write(&out), Err(Error::Shape(_))));
    // 1-bit data that does not fill whole bytes, or values out of range.
    fil.header.nbits = Some(1);
    fil.header.nchans = Some(3);
    fil.data = DynArray2::U8(Array2::zeros((3, 5)));
    assert!(fil.write(&out).is_err());
    fil.data = DynArray2::U8(Array2::from_elem((3, 8), 2));
    assert!(fil.write(&out).is_err());
    assert!(!out.exists());

    let mut tim = TimeSeries::read(data("test_ui8.tim")).unwrap();
    tim.header.nbits = Some(1);
    tim.data = DynArray1::U8(Array1::zeros(5));
    assert!(tim.write(&out).is_err());
    assert!(!out.exists());

    // A valid write works.
    let fil = Filterbank::read(data("test.fil")).unwrap();
    fil.write(&out).unwrap();
    assert_eq!(fs::read(&out).unwrap(), fs::read(data("test.fil")).unwrap());
}

#[test]
fn multiple_ifs_and_missing() {
    // The same samples read as two IFs: half as many samples, twice the rows.
    let mut fil = Filterbank::read(data("test.fil")).unwrap();
    let (nchans, nsamples) = (fil.nchans(), fil.nsamples());
    fil.header.nifs = Some(2);
    fil.header.nchans = Some(nchans as i32 / 2);
    let raw = fil.header.to_bytes().unwrap();
    let body = &fs::read(data("test.fil")).unwrap()[Filterbank::read(data("test.fil"))
        .unwrap()
        .header
        .to_bytes()
        .unwrap()
        .len()..];
    let two = Filterbank::from_bytes(&[raw.as_slice(), body].concat()).unwrap();
    assert_eq!((two.nchans(), two.nsamples()), (nchans, nsamples));
    assert_eq!(two.to_bytes().unwrap(), [raw.as_slice(), body].concat());
    fil.header.nchans = None;
    fil.header.nifs = None;
    assert!(matches!(fil.to_bytes(), Err(Error::Missing(_))));
}
