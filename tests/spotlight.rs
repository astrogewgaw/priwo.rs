//! SPOTLIGHT beam headers.
//!
//! The header here is synthetic: it has the layout that arachne writes, which
//! is that of SPOTLIGHT's own tools.

use priwo::record::{Record, Value};
use priwo::spotlight::{format_header, parse_header, read_header, write_header};

const HEAD: &str = "\
Header file                = d.raw.3.ahdr
Beam ID                    = 3
Host ID                    = 3
Host name                  = rggpu23
GTAC code                  = 50_042
Observer                   = Second
GTAC title                 = A test
Source                     = CRAB
Source RA (Rad)            = 2.500000
Source DEC (Rad)           = 0.250000
Channels                   = 4096
Bandwidth (MHz)            = 200.000000
Frequency Ch. 0  (Hz)      = 550000000.000000
Channel width (Hz)         = 48828.125000
Sampling time  (uSec)      = 1310.72
Antenna mask pol1          = 0x5
Antennas pol1              = C00 C02\x20
Antenna mask pol2          = 0x20000000
Antennas pol2              = W06\x20
Beam mode                  = PC
No. of stokes              = 1
Num bits/sample            = 8
De-Disperion DM            = 12.500000
## -------------------------------------------------------
No. of PC Baselines        = 6
Total No. of Beams         = 160\x20
Total No. of Beams/host    = 10
## -         RA             DEC   BM-Idx   BM-SubIdx
";
const TAIL: &str = "\
Date                       = 27/12/2026
IST Time                   = 16:44:03.123456789
";

fn beam_line(i: usize) -> String {
    let ra = 0.25 + 0.0625 * i as f64;
    format!("{ra:15.10}   -0.5000000000       {}           3\n", 30 + i)
}

fn header() -> String {
    let beams: String = (0..10).map(beam_line).collect();
    format!("{HEAD}{beams}{TAIL}")
}

/// The same band, with channel 0 at the top.
fn top_down() -> String {
    header()
        .replace("= 550000000.0", "= 750000000.0")
        .replace("= 48828.125", "= -48828.125")
}

fn remove(h: &mut Record, key: &str) {
    h.fields.retain(|(k, _)| k != key);
}

#[test]
fn round_trips() {
    for text in [
        header(),
        top_down(),
        header().replace("= A test\n", "= A test  \n"),
        format!("{HEAD}{TAIL}"),
        header().replace("= 12.500000", "= NA"),
        // The stated bandwidth is not channels x channel width.
        header().replace("= 200.000000", "= 199.500000"),
        header()
            .replace("= 0x5\n", "= 0x0\n")
            .replace("= C00 C02 ", "= "),
        header().replace("Observer                   = Second\n", ""),
        top_down().replace("= 4096", "= 1"),
    ] {
        assert_eq!(format_header(&parse_header(&text).unwrap()).unwrap(), text);
    }
}

#[test]
fn units() {
    let h = parse_header(&top_down()).unwrap();
    assert_eq!(h.f64("f0"), Some(750.0));
    assert_eq!(h.f64("fh"), Some(750.0));
    assert_eq!(h.f64("fl"), Some(750.0 - 200.0 + 0.048828125 / 2.0));
    assert_eq!(h.f64("df"), Some(0.048828125));
    assert_eq!(h.f64("bw"), Some(200.0));
    assert_eq!(h.f64("dt"), Some(1310.72));
}

#[test]
fn beams() {
    let mut h = parse_header(&header()).unwrap();
    let Some(Value::MapList(beams)) = h.get("beams").cloned() else {
        panic!("no beams");
    };
    assert_eq!(beams.len(), 10);
    assert_eq!(beams[1][0], ("ra".to_string(), 0.3125));
    assert_eq!(beams[1][2], ("bmidx".to_string(), 31.0));
    assert_eq!(h.get("coords"), Some(&Value::Map(beams[9].clone())));
    remove(&mut h, "beams");
    let last = format!("{HEAD}{}{TAIL}", beam_line(9));
    assert_eq!(format_header(&h).unwrap(), last);
}

#[test]
fn frequencies_keep_their_digits() {
    // A fixed linear congruential sequence of frequencies, in microhertz.
    let mut x = 1u64;
    let mut next = |low: u64, high: u64| {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = low + (x >> 11) % (high - low);
        format!("{}.{:06}", v / 1_000_000, v % 1_000_000)
    };
    for i in 0..5_000 {
        let f0 = next(100_000_000_000_000, 1_500_000_000_000_000);
        let df = next(1_000_000_000, 1_000_000_000_000);
        let sign = if i % 2 == 0 { "" } else { "-" };
        let text = header()
            .replace("550000000.000000", &f0)
            .replace("48828.125000", &format!("{sign}{df}"));
        assert_eq!(format_header(&parse_header(&text).unwrap()).unwrap(), text);
    }
}

#[test]
fn signed_channel_width() {
    let mut h = parse_header(&header()).unwrap();
    h.set("f0", Value::Int(750));
    h.set("df", Value::Float(-0.048828125));
    remove(&mut h, "fl");
    remove(&mut h, "fh");
    assert_eq!(format_header(&h).unwrap(), top_down());
}

#[test]
fn errors_leave_the_file_alone() {
    let path = std::env::temp_dir().join(format!("priwo-spotlight-{}.ahdr", std::process::id()));
    let good = parse_header(&header()).unwrap();
    write_header(&good, &path).unwrap();
    assert_eq!(read_header(&path).unwrap(), good);

    let beam = |ra: f64, idx: f64| {
        let names = ["ra", "dec", "bmidx", "bmsubidx"];
        let values = [ra, 0.1, idx, 0.0];
        let beam = names.iter().map(|n| n.to_string()).zip(values).collect();
        Value::MapList(vec![beam])
    };
    let bad = [
        ("gtactitle", Value::Str("a = b".into())),
        ("gtactitle", Value::Str("a\nb".into())),
        ("source", Value::Int(1)),
        ("dt", Value::Float(f64::NAN)),
        ("f0", Value::Float(600.0)),
        ("nf", Value::Float(4096.0)),
        ("nbeams", Value::None),
        ("antX", Value::StrList(vec!["C00 C01".into()])),
        ("maskX", Value::BoolList(vec![true; 65])),
        ("maskX", Value::BoolList(vec![])),
        ("beams", beam(0.1, 1.5)),
        ("beams", beam(1e4, 1.0)),
        ("beams", Value::MapList(vec![vec![("ra".into(), 0.1)]])),
    ];
    for (key, value) in bad {
        let mut h = good.clone();
        h.set(key, value);
        assert!(write_header(&h, &path).is_err(), "{key}");
    }
    for key in [
        "f0", "df", "nf", "dt", "nbits", "nbeams", "istdate", "isttime",
    ] {
        let mut h = good.clone();
        remove(&mut h, key);
        assert!(write_header(&h, &path).is_err(), "{key}");
    }
    assert_eq!(std::fs::read_to_string(&path).unwrap(), header());
    std::fs::remove_file(&path).unwrap();
}
