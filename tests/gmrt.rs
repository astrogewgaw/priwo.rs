//! GMRT ASCII headers.

mod common;

use priwo::gmrt::{format_ahdr, parse_ahdr, read_ahdr, write_ahdr};
use priwo::record::Value;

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
