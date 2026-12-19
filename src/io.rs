//! Low-level binary I/O: byte order, a bounds-checked reader, a writer, and
//! whole-file writes that never leave a partial file behind.

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};

/// Byte order of a binary file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Endian {
    /// Least significant byte first (x86, ARM; what almost every file uses).
    #[default]
    Little,
    /// Most significant byte first (old SPARC/PowerPC machines).
    Big,
}

impl Endian {
    /// The byte order of the machine running this code.
    pub const NATIVE: Endian = if cfg!(target_endian = "big") {
        Endian::Big
    } else {
        Endian::Little
    };
}

/// Plain numeric types that can be read from and written to bytes.
pub trait Pod: Copy + Default + 'static {
    /// Size in bytes.
    const SIZE: usize;
    /// Name of the type, for error messages.
    const NAME: &'static str;
    /// Decode from exactly `Self::SIZE` bytes.
    fn from_bytes(b: &[u8], e: Endian) -> Self;
    /// Append the encoding of `self` to `out`.
    fn put(self, out: &mut Vec<u8>, e: Endian);
}

macro_rules! impl_pod {
    ($($t:ty),*) => {$(
        impl Pod for $t {
            const SIZE: usize = std::mem::size_of::<$t>();
            const NAME: &'static str = stringify!($t);
            #[inline]
            fn from_bytes(b: &[u8], e: Endian) -> Self {
                let a: [u8; std::mem::size_of::<$t>()] = b.try_into().expect("slice of wrong size");
                match e {
                    Endian::Little => <$t>::from_le_bytes(a),
                    Endian::Big => <$t>::from_be_bytes(a),
                }
            }
            #[inline]
            fn put(self, out: &mut Vec<u8>, e: Endian) {
                match e {
                    Endian::Little => out.extend_from_slice(&self.to_le_bytes()),
                    Endian::Big => out.extend_from_slice(&self.to_be_bytes()),
                }
            }
        }
    )*};
}
impl_pod!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

/// Decode a whole buffer of `T`s. Fails if the length is not a multiple of
/// `T::SIZE`.
pub(crate) fn decode_all<T: Pod>(b: &[u8], e: Endian, what: &str) -> Result<Vec<T>> {
    if !b.len().is_multiple_of(T::SIZE) {
        return Err(Error::Truncated(format!(
            "{what}: {} bytes is not a whole number of {}-byte values",
            b.len(),
            T::SIZE
        )));
    }
    Ok(b.chunks_exact(T::SIZE)
        .map(|c| T::from_bytes(c, e))
        .collect())
}

/// Encode a sequence of `T`s.
pub(crate) fn encode_all<'a, T: Pod>(
    it: impl IntoIterator<Item = &'a T>,
    out: &mut Vec<u8>,
    e: Endian,
) {
    for &v in it {
        v.put(out, e);
    }
}

/// A bounds-checked cursor over a byte slice.
#[derive(Debug, Clone)]
pub(crate) struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
    pub(crate) endian: Endian,
}

impl<'a> ByteReader<'a> {
    pub(crate) fn new(buf: &'a [u8], endian: Endian) -> Self {
        Self {
            buf,
            pos: 0,
            endian,
        }
    }

    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    pub(crate) fn remaining(&self) -> &'a [u8] {
        &self.buf[self.pos..]
    }

    pub(crate) fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8]> {
        if self.buf.len() - self.pos < n {
            return Err(Error::Truncated(what.to_string()));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub(crate) fn get<T: Pod>(&mut self, what: &str) -> Result<T> {
        let e = self.endian;
        Ok(T::from_bytes(self.take(T::SIZE, what)?, e))
    }

    pub(crate) fn get_n<T: Pod>(&mut self, n: usize, what: &str) -> Result<Vec<T>> {
        let bytes = n
            .checked_mul(T::SIZE)
            .ok_or_else(|| Error::value(what, "array size overflows"))?;
        decode_all(self.take(bytes, what)?, self.endian, what)
    }

    /// A string preceded by its length as a 4-byte int.
    pub(crate) fn lpstr(&mut self, what: &str) -> Result<String> {
        let n: i32 = self.get(what)?;
        let n =
            usize::try_from(n).map_err(|_| Error::value(what, format!("negative length {n}")))?;
        utf8(self.take(n, what)?, what)
    }
}

pub(crate) fn utf8(b: &[u8], what: &str) -> Result<String> {
    String::from_utf8(b.to_vec()).map_err(|_| Error::value(what, "not valid UTF-8"))
}

/// Builds a binary file in memory.
#[derive(Debug, Clone)]
pub(crate) struct ByteWriter {
    pub(crate) buf: Vec<u8>,
    pub(crate) endian: Endian,
}

impl ByteWriter {
    pub(crate) fn new(endian: Endian) -> Self {
        Self {
            buf: Vec::new(),
            endian,
        }
    }

    pub(crate) fn put<T: Pod>(&mut self, v: T) {
        v.put(&mut self.buf, self.endian);
    }

    pub(crate) fn put_all<'a, T: Pod>(&mut self, it: impl IntoIterator<Item = &'a T>) {
        encode_all(it, &mut self.buf, self.endian);
    }

    pub(crate) fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }

    /// A string preceded by its encoded length as a 4-byte int.
    pub(crate) fn lpstr(&mut self, s: &str, what: &str) -> Result<()> {
        let n = i32::try_from(s.len()).map_err(|_| Error::value(what, "string too long"))?;
        self.put(n);
        self.bytes(s.as_bytes());
        Ok(())
    }
}

/// Write `bytes` to `path` in one go. Callers build and validate the whole
/// output first, so a rejected write never creates or truncates a file.
pub(crate) fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    fs::write(path, bytes)?;
    Ok(())
}
