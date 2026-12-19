//! The error type shared by every reader and writer in priwo.

use thiserror::Error;

/// Everything that can go wrong while reading or writing a file.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// An error from the operating system.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// The data ended before a complete item could be read.
    #[error("unexpected end of data while reading {0}")]
    Truncated(String),

    /// The data does not start the way the format requires.
    #[error("not a valid {0} file")]
    BadMagic(&'static str),

    /// A key that the format does not define.
    #[error("unknown key `{0}`")]
    UnknownKey(String),

    /// A required field is absent.
    #[error("missing required field `{0}`")]
    Missing(String),

    /// A field holds a value that is out of range or cannot be represented.
    #[error("invalid value for `{key}`: {msg}")]
    Value {
        /// The field.
        key: String,
        /// What is wrong with it.
        msg: String,
    },

    /// A text file could not be parsed.
    #[error("line {line}: {msg}")]
    Parse {
        /// The 1-based line number.
        line: usize,
        /// What went wrong.
        msg: String,
    },

    /// Data does not have the shape that the metadata implies.
    #[error("wrong data shape: {0}")]
    Shape(String),

    /// Data does not have the element type that the metadata implies.
    #[error("wrong data type: expected {expected}, got {got}")]
    DType {
        /// The type the metadata requires.
        expected: String,
        /// The type that was supplied.
        got: String,
    },

    /// A valid feature of the format that priwo does not support yet.
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// An error from cfitsio.
    #[cfg(feature = "psrfits")]
    #[error("FITS error: {0}")]
    Fits(#[from] fitsio::errors::Error),
}

impl Error {
    pub(crate) fn value(key: impl Into<String>, msg: impl Into<String>) -> Self {
        Error::Value {
            key: key.into(),
            msg: msg.into(),
        }
    }

    pub(crate) fn parse(line: usize, msg: impl Into<String>) -> Self {
        Error::Parse {
            line,
            msg: msg.into(),
        }
    }
}

/// `Result` with priwo's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;
