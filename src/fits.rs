//! A minimal FITS reader and writer: headers, raw HDU data, and binary-table
//! columns.
//!
//! This is just enough FITS for PSRFITS: a file is a list of HDUs, each a
//! header of 80-character cards and a block of data, both padded to 2880
//! bytes. Data are kept as raw bytes, so a file that is read and written back
//! is byte-identical. Binary-table columns can be read and written as typed
//! arrays.
//!
//! Not supported: variable-length array columns (`P`/`Q`) beyond their raw
//! bytes, long-string `CONTINUE` cards, and `TSCALn`/`TZEROn` scaling (values
//! are returned as stored).

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::io::{Endian, Pod, decode_all, encode_all, write_file};

const BLOCK: usize = 2880;
const CARD: usize = 80;

/// A header card's value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// A string.
    Str(String),
    /// A logical (`T` or `F`).
    Bool(bool),
    /// An integer.
    Int(i64),
    /// A floating-point number.
    Float(f64),
    /// Anything else (such as a complex number), as written.
    Other(String),
}

impl Value {
    /// Format the value field of a fixed-format card (columns 11 onwards).
    fn format(&self) -> String {
        match self {
            Value::Str(s) => {
                let q = s.replace('\'', "''");
                format!("'{q:<8}'")
            }
            Value::Bool(b) => format!("{:>20}", if *b { "T" } else { "F" }),
            Value::Int(i) => format!("{i:>20}"),
            Value::Float(f) => {
                let mut s = format!("{f:?}").to_uppercase();
                if !s.contains(['.', 'E']) {
                    s.push_str(".0");
                }
                format!("{s:>20}")
            }
            Value::Other(s) => format!("{s:>20}"),
        }
    }
}

impl From<&str> for Value {
    fn from(s: &str) -> Self {
        Value::Str(s.to_string())
    }
}
impl From<String> for Value {
    fn from(s: String) -> Self {
        Value::Str(s)
    }
}
impl From<bool> for Value {
    fn from(b: bool) -> Self {
        Value::Bool(b)
    }
}
impl From<i64> for Value {
    fn from(i: i64) -> Self {
        Value::Int(i)
    }
}
impl From<f64> for Value {
    fn from(f: f64) -> Self {
        Value::Float(f)
    }
}

/// One 80-character header card, kept exactly as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Card(String);

impl Card {
    /// Build a `KEY = value / comment` card.
    pub fn new(key: &str, value: &Value, comment: Option<&str>) -> Result<Self> {
        if key.len() > 8
            || !key
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
        {
            return Err(Error::value(key, "not a valid FITS keyword"));
        }
        let mut s = format!("{key:<8}= {}", value.format());
        if let Some(c) = comment {
            s.push_str(" / ");
            s.push_str(c);
        }
        Card::from_text(&s)
    }

    /// A card from text, padded with spaces to 80 characters.
    pub fn from_text(s: &str) -> Result<Self> {
        if !s.is_ascii() || s.len() > CARD {
            return Err(Error::value(
                "card",
                format!("`{s}` is not ASCII or is longer than 80 characters"),
            ));
        }
        Ok(Card(format!("{s:<80}")))
    }

    /// The 80 characters of the card.
    pub fn text(&self) -> &str {
        &self.0
    }

    /// The keyword.
    pub fn key(&self) -> &str {
        self.0[..8].trim_end()
    }

    fn has_value(&self) -> bool {
        &self.0[8..10] == "= "
    }

    /// The value, if the card has one.
    pub fn value(&self) -> Option<Value> {
        if !self.has_value() {
            return None;
        }
        let v = self.0[10..].trim_start();
        if let Some(rest) = v.strip_prefix('\'') {
            let mut out = String::new();
            let mut chars = rest.chars().peekable();
            while let Some(c) = chars.next() {
                if c == '\'' {
                    if chars.peek() == Some(&'\'') {
                        chars.next();
                        out.push('\'');
                    } else {
                        break;
                    }
                } else {
                    out.push(c);
                }
            }
            return Some(Value::Str(out.trim_end().to_string()));
        }
        let v = v.split('/').next().unwrap_or("").trim();
        if v.is_empty() {
            return None;
        }
        Some(match v {
            "T" => Value::Bool(true),
            "F" => Value::Bool(false),
            _ => {
                if let Ok(i) = v.parse::<i64>() {
                    Value::Int(i)
                } else if let Ok(f) = v.replace(['D', 'd'], "E").parse::<f64>() {
                    Value::Float(f)
                } else {
                    Value::Other(v.to_string())
                }
            }
        })
    }

    /// The comment after the value, if any.
    pub fn comment(&self) -> Option<&str> {
        if !self.has_value() {
            return None;
        }
        // Skip a quoted string before looking for '/'.
        let v = &self.0[10..];
        let mut in_str = false;
        for (i, c) in v.char_indices() {
            match c {
                '\'' => in_str = !in_str,
                '/' if !in_str => return Some(v[i + 1..].trim()),
                _ => {}
            }
        }
        None
    }
}

/// A FITS header: its cards, without the final `END`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Header {
    /// The cards, in order.
    pub cards: Vec<Card>,
}

impl Header {
    fn parse(buf: &[u8], at: &mut usize) -> Result<Self> {
        let mut cards = Vec::new();
        loop {
            let block = buf
                .get(*at..*at + BLOCK)
                .ok_or_else(|| Error::Truncated("FITS header".into()))?;
            *at += BLOCK;
            for c in block.as_chunks::<CARD>().0 {
                let text = std::str::from_utf8(c)
                    .ok()
                    .filter(|s| s.is_ascii())
                    .ok_or_else(|| Error::value("card", "not ASCII"))?;
                let card = Card(text.to_string());
                if card.key() == "END" {
                    return Ok(Header { cards });
                }
                cards.push(card);
            }
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        let start = out.len();
        for c in &self.cards {
            out.extend_from_slice(c.0.as_bytes());
        }
        out.extend_from_slice(format!("{:<80}", "END").as_bytes());
        let pad = (BLOCK - (out.len() - start) % BLOCK) % BLOCK;
        out.extend(std::iter::repeat_n(b' ', pad));
    }

    /// The card with this keyword.
    pub fn card(&self, key: &str) -> Option<&Card> {
        self.cards.iter().find(|c| c.key() == key && c.has_value())
    }

    /// The value of a keyword.
    pub fn get(&self, key: &str) -> Option<Value> {
        self.card(key)?.value()
    }

    /// A string value.
    pub fn str(&self, key: &str) -> Option<String> {
        match self.get(key)? {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    /// An integer value.
    pub fn int(&self, key: &str) -> Option<i64> {
        match self.get(key)? {
            Value::Int(i) => Some(i),
            _ => None,
        }
    }

    /// A numeric value, as a float.
    pub fn float(&self, key: &str) -> Option<f64> {
        match self.get(key)? {
            Value::Int(i) => Some(i as f64),
            Value::Float(f) => Some(f),
            _ => None,
        }
    }

    /// A logical value.
    pub fn bool(&self, key: &str) -> Option<bool> {
        match self.get(key)? {
            Value::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// Set a keyword, replacing its card (and keeping as much of its comment as
    /// fits, unless a new one is given) or appending a new card.
    pub fn set(&mut self, key: &str, value: impl Into<Value>, comment: Option<&str>) -> Result<()> {
        let value = value.into();
        match self
            .cards
            .iter()
            .position(|c| c.key() == key && c.has_value())
        {
            Some(i) => {
                // What `KEY     = value / ` leaves of the card.
                let room = CARD.saturating_sub(10 + value.format().len() + 3);
                let old = self.cards[i]
                    .comment()
                    .map(|c| c[..c.len().min(room)].trim_end())
                    .filter(|c| !c.is_empty());
                self.cards[i] = Card::new(key, &value, comment.or(old))?;
            }
            None => self.cards.push(Card::new(key, &value, comment)?),
        }
        Ok(())
    }

    fn req_int(&self, key: &str) -> Result<i64> {
        self.int(key).ok_or_else(|| Error::Missing(key.into()))
    }

    /// Size in bytes of the data that follow this header (without padding).
    pub fn data_size(&self) -> Result<usize> {
        let bitpix = self.req_int("BITPIX")?;
        let naxis = self.req_int("NAXIS")?;
        if naxis == 0 {
            return Ok(0);
        }
        let mut n: i64 = 1;
        for i in 1..=naxis {
            n = n
                .checked_mul(self.req_int(&format!("NAXIS{i}"))?)
                .ok_or_else(|| Error::value("NAXIS", "data size overflows"))?;
        }
        let pcount = self.int("PCOUNT").unwrap_or(0);
        let gcount = self.int("GCOUNT").unwrap_or(1);
        let size = pcount
            .checked_add(n)
            .and_then(|v| v.checked_mul(gcount))
            .and_then(|v| v.checked_mul(bitpix.checked_abs()? / 8))
            .ok_or_else(|| Error::value("NAXIS", "data size overflows"))?;
        usize::try_from(size).map_err(|_| Error::value("NAXIS", "negative data size"))
    }
}

/// The element type of a binary-table column (its `TFORMn` letter).
pub trait FitsType: Pod {
    /// The `TFORMn` letter.
    const CODE: char;
}
impl FitsType for u8 {
    const CODE: char = 'B';
}
impl FitsType for i16 {
    const CODE: char = 'I';
}
impl FitsType for i32 {
    const CODE: char = 'J';
}
impl FitsType for i64 {
    const CODE: char = 'K';
}
impl FitsType for f32 {
    const CODE: char = 'E';
}
impl FitsType for f64 {
    const CODE: char = 'D';
}

/// A binary-table column.
#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    /// `TTYPEn`.
    pub name: String,
    /// The `TFORMn` letter.
    pub code: char,
    /// Elements per row (for `X`, bits per row).
    pub repeat: usize,
    /// Byte offset of the column within a row.
    pub offset: usize,
    /// Bytes per row.
    pub width: usize,
    /// `TDIMn`, in FITS (Fortran) order, if given.
    pub dim: Option<Vec<usize>>,
}

fn parse_tform(s: &str) -> Result<(usize, char, usize)> {
    let s = s.trim();
    let i = s
        .find(|c: char| !c.is_ascii_digit())
        .ok_or_else(|| Error::value("TFORM", format!("`{s}` has no type")))?;
    let repeat: usize = if i == 0 {
        1
    } else {
        s[..i]
            .parse()
            .map_err(|_| Error::value("TFORM", format!("bad repeat count in `{s}`")))?
    };
    let code = s[i..].chars().next().expect("non-empty");
    let size = match code {
        'L' | 'B' | 'A' => repeat,
        'X' => repeat.div_ceil(8),
        'I' => 2 * repeat,
        'J' | 'E' => 4 * repeat,
        'K' | 'D' | 'C' | 'P' => 8 * repeat,
        'M' | 'Q' => 16 * repeat,
        _ => return Err(Error::value("TFORM", format!("unknown type in `{s}`"))),
    };
    Ok((repeat, code, size))
}

/// One HDU: a header and its data.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Hdu {
    /// The header.
    pub header: Header,
    /// The data, without the padding to 2880 bytes (big-endian, as stored).
    pub data: Vec<u8>,
}

impl Hdu {
    /// `EXTNAME`, if set.
    pub fn name(&self) -> Option<String> {
        self.header.str("EXTNAME")
    }

    /// Whether this is a binary table.
    pub fn is_bintable(&self) -> bool {
        self.header.str("XTENSION").as_deref() == Some("BINTABLE")
    }

    /// Number of rows of a table.
    pub fn nrows(&self) -> usize {
        self.header.int("NAXIS2").unwrap_or(0).max(0) as usize
    }

    /// The columns of a binary table.
    pub fn columns(&self) -> Result<Vec<Column>> {
        if !self.is_bintable() {
            return Err(Error::Unsupported(
                "columns of an HDU that is not a BINTABLE".into(),
            ));
        }
        let n = self.header.int("TFIELDS").unwrap_or(0);
        let mut offset = 0;
        let mut cols = Vec::new();
        for i in 1..=n {
            let form = self
                .header
                .str(&format!("TFORM{i}"))
                .ok_or_else(|| Error::Missing(format!("TFORM{i}")))?;
            let (repeat, code, width) = parse_tform(&form)?;
            let dim = self.header.str(&format!("TDIM{i}")).map(|d| {
                d.trim_matches(|c| c == '(' || c == ')' || c == ' ')
                    .split(',')
                    .filter_map(|x| x.trim().parse().ok())
                    .collect()
            });
            cols.push(Column {
                name: self.header.str(&format!("TTYPE{i}")).unwrap_or_default(),
                code,
                repeat,
                offset,
                width,
                dim,
            });
            offset += width;
        }
        let row = self.header.int("NAXIS1").unwrap_or(0) as usize;
        if offset != row {
            return Err(Error::value(
                "NAXIS1",
                format!("columns take {offset} bytes per row, but NAXIS1 = {row}"),
            ));
        }
        Ok(cols)
    }

    /// A column by name (case-insensitive, as FITS requires).
    pub fn column(&self, name: &str) -> Result<Column> {
        self.columns()?
            .into_iter()
            .find(|c| c.name.eq_ignore_ascii_case(name))
            .ok_or_else(|| Error::Missing(format!("column {name}")))
    }

    fn row_len(&self) -> usize {
        self.header.int("NAXIS1").unwrap_or(0).max(0) as usize
    }

    /// The raw bytes of a column, row by row.
    pub fn column_bytes(&self, name: &str) -> Result<Vec<&[u8]>> {
        let c = self.column(name)?;
        let row = self.row_len();
        (0..self.nrows())
            .map(|r| {
                self.data
                    .get(r * row + c.offset..r * row + c.offset + c.width)
                    .ok_or_else(|| Error::Truncated("table data".into()))
            })
            .collect()
    }

    /// A whole column as one flat array: row after row, `repeat` values per
    /// row. The column's type must be `T`.
    pub fn read_col<T: FitsType>(&self, name: &str) -> Result<Vec<T>> {
        let c = self.column(name)?;
        if c.code != T::CODE {
            return Err(Error::DType {
                expected: format!("TFORM {}", c.code),
                got: format!("{} ({})", T::NAME, T::CODE),
            });
        }
        let mut out = Vec::with_capacity(self.nrows() * c.repeat);
        for b in self.column_bytes(name)? {
            out.extend(decode_all::<T>(b, Endian::Big, name)?);
        }
        Ok(out)
    }

    /// A numeric column of any type (`B`, `I`, `J`, `K`, `E` or `D`) as
    /// `f64`.
    pub fn read_col_f64(&self, name: &str) -> Result<Vec<f64>> {
        let c = self.column(name)?;
        Ok(match c.code {
            'B' => self
                .read_col::<u8>(name)?
                .into_iter()
                .map(f64::from)
                .collect(),
            'I' => self
                .read_col::<i16>(name)?
                .into_iter()
                .map(f64::from)
                .collect(),
            'J' => self
                .read_col::<i32>(name)?
                .into_iter()
                .map(f64::from)
                .collect(),
            'K' => self
                .read_col::<i64>(name)?
                .into_iter()
                .map(|v| v as f64)
                .collect(),
            'E' => self
                .read_col::<f32>(name)?
                .into_iter()
                .map(f64::from)
                .collect(),
            'D' => self.read_col::<f64>(name)?,
            other => {
                return Err(Error::DType {
                    expected: "a numeric column".into(),
                    got: format!("TFORM {other}"),
                });
            }
        })
    }

    /// A string (`A`) column, one string per row, trailing spaces and NULs
    /// removed.
    pub fn read_strings(&self, name: &str) -> Result<Vec<String>> {
        let c = self.column(name)?;
        if c.code != 'A' {
            return Err(Error::DType {
                expected: format!("TFORM {}", c.code),
                got: "A".into(),
            });
        }
        self.column_bytes(name)?
            .into_iter()
            .map(|b| {
                let end = b.iter().position(|&x| x == 0).unwrap_or(b.len());
                crate::io::utf8(&b[..end], name).map(|s| s.trim_end().to_string())
            })
            .collect()
    }

    /// Replace a whole column, given as one flat array as from
    /// [`read_col`](Self::read_col).
    pub fn write_col<T: FitsType>(&mut self, name: &str, values: &[T]) -> Result<()> {
        let c = self.column(name)?;
        if c.code != T::CODE {
            return Err(Error::DType {
                expected: format!("TFORM {}", c.code),
                got: format!("{} ({})", T::NAME, T::CODE),
            });
        }
        let n = self.nrows() * c.repeat;
        if values.len() != n {
            return Err(Error::Shape(format!(
                "column {name} holds {n} values, got {}",
                values.len()
            )));
        }
        let mut buf = Vec::with_capacity(n * T::SIZE);
        encode_all(values, &mut buf, Endian::Big);
        self.write_col_bytes(name, &buf)
    }

    /// Replace the raw bytes of a column (as needed for bit-packed data).
    pub fn write_col_bytes(&mut self, name: &str, bytes: &[u8]) -> Result<()> {
        let c = self.column(name)?;
        let n = self.nrows() * c.width;
        if bytes.len() != n {
            return Err(Error::Shape(format!(
                "column {name} holds {n} bytes, got {}",
                bytes.len()
            )));
        }
        let row = self.row_len();
        if self.data.len() < self.nrows() * row {
            return Err(Error::Truncated("table data".into()));
        }
        for (r, chunk) in bytes.chunks(c.width.max(1)).enumerate() {
            let at = r * row + c.offset;
            self.data[at..at + c.width].copy_from_slice(chunk);
        }
        Ok(())
    }
}

/// A FITS file.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FitsFile {
    /// The HDUs; the first is the primary HDU.
    pub hdus: Vec<Hdu>,
    /// Bytes after the last HDU, if any, kept so that a round-trip is exact.
    pub trailing: Vec<u8>,
}

impl FitsFile {
    /// Parse a FITS file held in memory.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        if !buf.starts_with(b"SIMPLE  =") {
            return Err(Error::BadMagic("FITS"));
        }
        if buf.len() < BLOCK {
            return Err(Error::Truncated("FITS header".into()));
        }
        let mut at = 0;
        let mut hdus = Vec::new();
        while buf.len() - at >= BLOCK {
            let start = at;
            let header = match Header::parse(buf, &mut at) {
                Ok(h) => h,
                // Data after the last HDU that is not a header.
                Err(_) if !hdus.is_empty() && !buf[start..].starts_with(b"XTENSION") => {
                    at = start;
                    break;
                }
                Err(e) => return Err(e),
            };
            let size = header.data_size()?;
            let data = buf
                .get(at..at + size)
                .ok_or_else(|| Error::Truncated("FITS data".into()))?
                .to_vec();
            at += size.div_ceil(BLOCK) * BLOCK;
            if at > buf.len() {
                return Err(Error::Truncated("FITS data padding".into()));
            }
            hdus.push(Hdu { header, data });
        }
        Ok(FitsFile {
            hdus,
            trailing: buf[at..].to_vec(),
        })
    }

    /// Read a FITS file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&fs::read(path)?)
    }

    /// Encode the file, checking that every HDU's data match its header.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for (i, h) in self.hdus.iter().enumerate() {
            let size = h.header.data_size()?;
            if size != h.data.len() {
                return Err(Error::Shape(format!(
                    "HDU {i}: header implies {size} bytes of data, found {}",
                    h.data.len()
                )));
            }
            h.header.encode(&mut out);
            out.extend_from_slice(&h.data);
            let pad = (BLOCK - h.data.len() % BLOCK) % BLOCK;
            out.extend(std::iter::repeat_n(0u8, pad));
        }
        out.extend_from_slice(&self.trailing);
        Ok(out)
    }

    /// Write the file.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_file(path.as_ref(), &self.to_bytes()?)
    }

    /// The first HDU with this `EXTNAME`.
    pub fn hdu(&self, name: &str) -> Option<&Hdu> {
        self.hdus.iter().find(|h| h.name().as_deref() == Some(name))
    }

    /// Mutable access to the first HDU with this `EXTNAME`.
    pub fn hdu_mut(&mut self, name: &str) -> Option<&mut Hdu> {
        self.hdus
            .iter_mut()
            .find(|h| h.name().as_deref() == Some(name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cards() {
        let c = Card::new("OBS_MODE", &"SEARCH".into(), Some("mode")).unwrap();
        assert_eq!(c.text().len(), 80);
        assert_eq!(c.key(), "OBS_MODE");
        assert_eq!(c.value(), Some(Value::Str("SEARCH".into())));
        assert_eq!(c.comment(), Some("mode"));
        let c = Card::new("NBITS", &Value::Int(8), None).unwrap();
        assert_eq!(&c.text()[..30], "NBITS   =                    8");
        let c = Card::new("TBIN", &Value::Float(6.4e-5), None).unwrap();
        assert_eq!(c.value(), Some(Value::Float(6.4e-5)));
        let c = Card::from_text("OBSERVER= 'O''Neil / x' / who").unwrap();
        assert_eq!(c.value(), Some(Value::Str("O'Neil / x".into())));
        assert_eq!(c.comment(), Some("who"));
        let c = Card::from_text("XTEST   = 1.5D3").unwrap();
        assert_eq!(c.value(), Some(Value::Float(1500.0)));
        assert!(Card::new("lower", &Value::Int(1), None).is_err());
    }

    #[test]
    fn tform() {
        assert_eq!(parse_tform("1024B").unwrap(), (1024, 'B', 1024));
        assert_eq!(parse_tform("D").unwrap(), (1, 'D', 8));
        assert_eq!(parse_tform("12X").unwrap(), (12, 'X', 2));
        assert!(parse_tform("3Z").is_err());
    }
}
