//! GMRT ASCII headers.

mod common;

use ndarray::Array2;
use priwo::gmrt::{GmrtRaw, HeaderKind, format_ahdr, parse_ahdr, read_ahdr, read_hdr, write_ahdr};
use priwo::record::Value;
use priwo::{DynArray2, Error};

fn text() -> String {
    std::fs::read_to_string(common::data("test_gmrt.ahdr")).unwrap()
}

#[test]
fn round_trips() {
    let real = text();
    for (old, new) in [
        ("= 48828.125", "= -48828.125"),
        ("= F240114A Campaign\n", "= F240114A Campaign \n"),
        // The stated bandwidth is not channels x channel width.
        ("= 200.000000", "= 199.500000"),
        ("Host ID  ", "Beam ID                    = 2\nHost ID  "),
        (
            "PFB                        = OFF ",
            "PFB                        = ON ",
        ),
        ("taps         = NA", "taps         = 4"),
        ("DM            = 0.000000", "DM            = NA"),
        ("Observer                   = Ujjwal Panda\n", ""),
    ] {
        let changed = real.replace(old, new);
        assert_ne!(changed, real);
        assert_eq!(
            format_ahdr(&parse_ahdr(&changed).unwrap()).unwrap(),
            changed
        );
    }
}

#[test]
fn numbers_keep_their_digits() {
    let real = text();
    let mut x = 1u64;
    let mut next = |low: u64, high: u64| {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        low + (x >> 11) % (high - low)
    };
    for i in 0..5_000 {
        let f0 = next(100_000_000_000_000, 1_500_000_000_000_000);
        let df = next(1_000_000_000, 1_000_000_000_000);
        let dt = next(100, 10_000_000);
        let micro = |v: u64| format!("{}.{:06}", v / 1_000_000, v % 1_000_000);
        let sign = if i % 2 == 0 { "" } else { "-" };
        let changed = real
            .replace("550000000.000000", &micro(f0))
            .replace("48828.125000", &format!("{sign}{}", micro(df)))
            .replace("655.36", &format!("{}.{:02}", dt / 100, dt % 100));
        assert_eq!(
            format_ahdr(&parse_ahdr(&changed).unwrap()).unwrap(),
            changed
        );
    }
}

#[test]
fn errors_leave_the_file_alone() {
    let path = std::env::temp_dir().join(format!("priwo-gmrt-{}.ahdr", std::process::id()));
    let good = parse_ahdr(&text()).unwrap();
    write_ahdr(&good, &path).unwrap();
    assert_eq!(read_ahdr(&path).unwrap(), good);
    for (key, value) in [
        ("gtactitle", Value::Str("a = b".into())),
        ("f0", Value::Float(600.0)),
        ("pfb", Value::Str("OFF".into())),
        ("walsh", Value::Int(1)),
        ("beamid", Value::None),
    ] {
        let mut h = good.clone();
        h.set(key, value);
        assert!(write_ahdr(&h, &path).is_err(), "{key}");
    }
    for key in ["f0", "df", "nf", "dt", "nbits", "istdate", "isttime"] {
        let mut h = good.clone();
        h.fields.retain(|(k, _)| k != key);
        assert!(write_ahdr(&h, &path).is_err(), "{key}");
    }
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text());
    std::fs::remove_file(&path).unwrap();
}

/// Made up: there is no real `.hdr` file to test with.
const HDR: &str = "\
# A made-up header.
Site : GMRT
Proposal :
Date : 27/12/2026
Num Channels : 4
Channel width : -0.5
Frequency Ch.1 : 500.0
Num bits/sample : 16
UTC : 12:34:56
Coordinates : 05:34:31.9, 22:00:52
Sampling Time : 0.001
";

/// `nt` samples of `nf` channels, in file order: 0, 1, 2, …
fn samples(nf: u16, nt: u16) -> (Vec<u8>, DynArray2) {
    let bytes = (0..nf * nt).flat_map(u16::to_le_bytes).collect();
    let data = Array2::from_shape_fn((nf.into(), nt.into()), |(f, t)| t as u16 * nf + f as u16);
    (bytes, DynArray2::U16(data))
}

#[test]
fn raw_with_hdr() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.raw");
    let hdr = dir.path().join("x.raw.hdr");
    let (bytes, data) = samples(4, 3);
    std::fs::write(&path, bytes).unwrap();
    std::fs::write(&hdr, HDR).unwrap();
    let raw = GmrtRaw::read(&path, HeaderKind::Hdr).unwrap();
    assert_eq!(raw.data, data);
    let h = raw.header;
    assert_eq!(h, read_hdr(&hdr).unwrap());
    assert_eq!(h.f64("dt"), Some(1000.0));
    assert_eq!(
        (h.f64("fl"), h.f64("fh"), h.f64("bw")),
        (Some(498.25), Some(500.0), Some(2.0))
    );
    assert_eq!(
        (h.str("ra"), h.str("dec")),
        (Some("05h34m31.9s"), Some("22d00m52s"))
    );
    assert_eq!(h.str("istdatetime"), Some("27/12/2026 12:34:56"));
    assert_eq!(h.str("proposal"), Some(""));

    // A channel count whose row size overflows 64 bits.
    let huge = HDR
        .replace(": 4\n", &format!(": {}\n", 1u64 << 61))
        .replace(": 16", ": 64");
    std::fs::write(&hdr, huge).unwrap();
    assert!(matches!(
        GmrtRaw::read(&path, HeaderKind::Hdr),
        Err(Error::Value { .. })
    ));
}

#[test]
fn raw_with_ahdr() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.raw");
    let (mut bytes, data) = samples(4096, 3);
    std::fs::write(dir.path().join("x.raw.ahdr"), text()).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    assert_eq!(GmrtRaw::read(&path, HeaderKind::Ahdr).unwrap().data, data);
    bytes.push(0);
    std::fs::write(&path, &bytes).unwrap();
    assert!(matches!(
        GmrtRaw::read(&path, HeaderKind::Ahdr),
        Err(Error::Truncated(_))
    ));
}
