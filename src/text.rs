//! Helpers for line-oriented text formats.

use crate::error::{Error, Result};

/// How a text file ends its lines, so that a round-trip reproduces it. A file
/// that mixes both endings is written with `\r\n` only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LineStyle {
    /// Lines end in `\r\n` rather than `\n`.
    pub crlf: bool,
    /// The last line ends with a line terminator.
    pub final_newline: bool,
}

impl LineStyle {
    pub(crate) fn unix() -> Self {
        LineStyle {
            crlf: false,
            final_newline: true,
        }
    }
}

/// Split text into lines without terminators, recording the line style.
pub(crate) fn split_lines(text: &str) -> (Vec<&str>, LineStyle) {
    let crlf = text.contains("\r\n");
    let final_newline = text.ends_with('\n');
    let body = text.strip_suffix('\n').unwrap_or(text);
    let lines = if text.is_empty() {
        Vec::new()
    } else {
        body.split('\n')
            .map(|l| {
                if crlf {
                    l.strip_suffix('\r').unwrap_or(l)
                } else {
                    l
                }
            })
            .collect()
    };
    (
        lines,
        LineStyle {
            crlf,
            final_newline,
        },
    )
}

/// Join lines with the given line style.
pub(crate) fn join_lines<S: AsRef<str>>(lines: &[S], style: LineStyle) -> String {
    let eol = if style.crlf { "\r\n" } else { "\n" };
    let mut s = String::new();
    for (i, l) in lines.iter().enumerate() {
        s.push_str(l.as_ref());
        if i + 1 < lines.len() || style.final_newline {
            s.push_str(eol);
        }
    }
    s
}

/// Bytes `a..b` of `line` (0-based, end exclusive), clamped to its length.
/// Fixed-column formats are ASCII; a non-ASCII boundary gives "".
pub(crate) fn cols(line: &str, a: usize, b: usize) -> &str {
    let b = b.min(line.len());
    if a >= b {
        return "";
    }
    line.get(a..b).unwrap_or("")
}

/// Whether `s` is one whitespace-separated field.
pub(crate) fn is_token(s: &str) -> bool {
    !s.is_empty() && !s.contains(char::is_whitespace)
}

pub(crate) fn utf8(buf: &[u8], what: &str) -> Result<String> {
    String::from_utf8(buf.to_vec()).map_err(|_| Error::value(what, "not valid UTF-8"))
}

/// Parse a float, accepting Fortran `D` exponents.
pub(crate) fn fortran_f64(s: &str) -> Option<f64> {
    let s = s.trim();
    if s.contains(['d', 'D']) {
        s.replace(['d', 'D'], "e").parse().ok()
    } else {
        s.parse().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_round_trip() {
        for t in ["a\nb\n", "a\r\nb\r\n", "a\nb", "", "\n", "a\n\n"] {
            let (l, s) = split_lines(t);
            assert_eq!(join_lines(&l, s), t, "{t:?}");
        }
        assert_eq!(fortran_f64("1.5D-3"), Some(1.5e-3));
        assert_eq!(cols("abc", 1, 10), "bc");
    }
}
