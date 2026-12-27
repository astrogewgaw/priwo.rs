//! I/O for common pulsar and FRB data formats.
//!
//! Every format is a plain, owned Rust type with the same four entry points:
//! `read(path)`, `from_bytes(&[u8])`, `to_bytes()` and `write(path)`.
//! Writers build and validate the whole output in memory before touching the
//! file, so a rejected write never leaves a partial file behind.
//!
//! - [`sigproc`]: SIGPROC filterbank (`.fil`) and time series (`.tim`).
//! - [`presto`]: PRESTO `.inf`, `.dat`, `.fft`, `.pfd` and `.bestprof`.
//! - [`timing`]: TEMPO/TEMPO2 par files, TOAs, polycos and residuals.
//! - [`psrfits`]: PSRFITS search- and fold-mode files, on a minimal pure-Rust
//!   [`fits`] reader and writer.
//! - [`gmrt`]: GMRT raw data and its headers (only ASCII headers can be
//!   written).
//! - [`spotlight`]: SPOTLIGHT beam headers.

#![warn(missing_docs)]

mod cfmt;
mod text;

pub mod array;
pub mod bits;
pub mod error;
pub mod fits;
pub mod gmrt;
pub mod io;
pub mod mjd;
pub mod presto;
pub mod psrfits;
pub mod record;
pub mod sigproc;
pub mod spotlight;
pub mod timing;

pub use array::{DType, DynArray1, DynArray2};
pub use error::{Error, Result};
pub use io::Endian;
pub use mjd::Mjd;
pub use text::LineStyle;
