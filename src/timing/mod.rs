//! TEMPO/TEMPO2 timing files: parameters (`.par`), TOAs (`.tim`), polycos and
//! residuals (`resid2.tmp`).
//!
//! References: TEMPO (<https://github.com/nanograv/tempo>,
//! <https://tempo.sourceforge.net>), TEMPO2
//! (<https://bitbucket.org/psrsoft/tempo2>) and PINT
//! (<https://github.com/nanograv/pint>).

mod par;
mod polycos;
mod residuals;
mod tim;

pub use par::{ParFile, ParLine, Param, parse_sexagesimal};
pub use polycos::{Polyco, Polycos};
pub use residuals::Residuals;
pub use tim::{TimFile, TimFormat, TimLine, Toa};
