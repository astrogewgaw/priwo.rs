//! C `printf`-compatible number formatting.
//!
//! Rust's `{}` and `{:e}` differ from C's `%g` and `%e` (exponent style,
//! trailing zeros), and PRESTO/TEMPO text files are written by C and Fortran.
//! Byte-identical round-trips need the C behaviour.

fn special(v: f64) -> Option<String> {
    if v.is_nan() {
        Some(if v.is_sign_negative() { "-nan" } else { "nan" }.into())
    } else if v.is_infinite() {
        Some(if v < 0.0 { "-inf" } else { "inf" }.into())
    } else {
        None
    }
}

/// Split Rust's `{:.*e}` output into mantissa and exponent.
fn rust_e(v: f64, prec: usize) -> (String, i32) {
    let s = format!("{:.*e}", prec, v);
    let (m, e) = s.split_once('e').expect("exponent");
    (m.to_string(), e.parse().expect("exponent"))
}

fn c_exp(exp: i32, marker: char) -> String {
    let sign = if exp < 0 { '-' } else { '+' };
    format!("{marker}{sign}{:02}", exp.abs())
}

/// C's `%.{prec}e`.
pub(crate) fn e(v: f64, prec: usize) -> String {
    if let Some(s) = special(v) {
        return s;
    }
    let (m, x) = rust_e(v, prec);
    format!("{m}{}", c_exp(x, 'e'))
}

/// Fortran-style `D` exponent with `prec` digits: `-1.234567890123456789D-05`.
pub(crate) fn fortran_d(v: f64, prec: usize) -> String {
    if let Some(s) = special(v) {
        return s;
    }
    let (m, x) = rust_e(v, prec);
    format!("{m}{}", c_exp(x, 'D'))
}

fn strip_zeros(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

/// C's `%.{prec}g`.
pub(crate) fn g(v: f64, prec: usize) -> String {
    if let Some(s) = special(v) {
        return s;
    }
    let p = prec.max(1);
    if v == 0.0 {
        return if v.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let (m, x) = rust_e(v, p - 1);
    if (x as i64) < p as i64 && x >= -4 {
        let s = format!("{:.*}", (p as i64 - 1 - x as i64) as usize, v);
        strip_zeros(&s).to_string()
    } else {
        format!("{}{}", strip_zeros(&m), c_exp(x, 'e'))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_c() {
        assert_eq!(g(0.0001234, 6), "0.0001234");
        assert_eq!(g(0.00001234, 6), "1.234e-05");
        assert_eq!(g(123456.0, 6), "123456");
        assert_eq!(g(1234567.0, 6), "1.23457e+06");
        assert_eq!(g(981.0, 12), "981");
        assert_eq!(g(-0.0, 12), "-0");
        assert_eq!(g(0.5, 15), "0.5");
        assert_eq!(g(6.4e-5, 15), "6.4e-05");
        assert_eq!(g(1.0e100, 3), "1e+100");
        assert_eq!(e(1234.5, 3), "1.234e+03");
        assert_eq!(e(-0.00012, 2), "-1.20e-04");
        assert_eq!(fortran_d(-1.5e-5, 4), "-1.5000D-05");
        assert_eq!(g(9.9999999, 3), "10");
    }
}
