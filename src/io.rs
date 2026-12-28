//! Low-level binary I/O: byte order, a bounds-checked reader, a writer, and
//! whole-file writes that never leave a partial file behind.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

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

/// A complete temporary file, waiting to be renamed to `target`. Removed if it
/// is dropped before that.
struct Staged {
    temporary: PathBuf,
    target: PathBuf,
}

impl Drop for Staged {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.temporary);
    }
}

/// Write `bytes` to a temporary file next to the file that `path` names,
/// following symbolic links. Pipes and devices are written directly.
fn stage(path: &Path, bytes: &[u8]) -> Result<Option<Staged>> {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let mut target = path.to_path_buf();
    // At most 40 links, as in Linux; this ends a loop of links.
    for _ in 0..40 {
        let Ok(link) = fs::read_link(&target) else {
            break;
        };
        target = target.parent().unwrap_or(Path::new("")).join(link);
    }
    let old = fs::metadata(&target).ok();
    if old.as_ref().is_some_and(|m| !m.is_file()) {
        fs::write(&target, bytes)?;
        return Ok(None);
    }
    if old.is_some() {
        // A rename would replace even a read-only file.
        OpenOptions::new().write(true).open(&target)?;
    }
    let n = COUNT.fetch_add(1, Ordering::Relaxed);
    let temporary = target.with_file_name(format!(".priwo-{}-{n}.tmp", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let staged = Staged { temporary, target };
    // Before the data, so that a private file is never readable by others.
    if let Some(m) = old {
        file.set_permissions(m.permissions())?;
    }
    file.write_all(bytes)?;
    Ok(Some(staged))
}

/// Write files that belong together. Every file is complete on disk before the
/// first one replaces an old file, so a failed write leaves the old files.
pub(crate) fn write_files(files: &[(&Path, &[u8])]) -> Result<()> {
    let staged = files
        .iter()
        .map(|(path, bytes)| stage(path, bytes))
        .collect::<Result<Vec<_>>>()?;
    for s in staged.iter().flatten() {
        fs::rename(&s.temporary, &s.target)?;
    }
    Ok(())
}

/// Write `bytes` to `path`, or leave the old file as it was.
pub(crate) fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    write_files(&[(path, bytes)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_write_leaves_old_files() {
        let dir = tempfile::tempdir().unwrap();
        let old = dir.path().join("old");
        write_file(&old, b"old").unwrap();
        let bad = dir.path().join("missing").join("x");
        assert!(write_files(&[(&old, b"new"), (&bad, b"new")]).is_err());
        assert_eq!(fs::read(&old).unwrap(), b"old");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        write_file(&old, b"new").unwrap();
        assert_eq!(fs::read(&old).unwrap(), b"new");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn keeps_links_and_permissions() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join("sub")).unwrap();
        let target = dir.path().join("sub/target");
        let link = dir.path().join("link");
        symlink("sub/target", &link).unwrap();
        // The link dangles at first.
        write_file(&link, b"one").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o640)).unwrap();
        write_file(&link, b"two").unwrap();
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(fs::read(&target).unwrap(), b"two");
        let mode = fs::metadata(&target).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o640);
        write_file(Path::new("/dev/null"), b"x").unwrap();
    }
}
