//! Arrays that keep the element type they had on disk.

use std::fmt;

use ndarray::{Array1, Array2};

/// The element type of a [`DynArray1`] or [`DynArray2`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// `u8`; also used for unpacked 1-, 2- and 4-bit samples.
    U8,
    /// `i8`.
    I8,
    /// `u16`.
    U16,
    /// `i16`.
    I16,
    /// `f32`.
    F32,
    /// `f64`.
    F64,
}

impl DType {
    /// Size of one element in bytes.
    pub fn size(self) -> usize {
        match self {
            DType::U8 | DType::I8 => 1,
            DType::U16 | DType::I16 => 2,
            DType::F32 => 4,
            DType::F64 => 8,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            DType::U8 => "u8",
            DType::I8 => "i8",
            DType::U16 => "u16",
            DType::I16 => "i16",
            DType::F32 => "f32",
            DType::F64 => "f64",
        })
    }
}

macro_rules! dyn_array {
    ($(#[$meta:meta])* $name:ident, $arr:ident, $shape:ty) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq)]
        pub enum $name {
            /// `u8` elements.
            U8($arr<u8>),
            /// `i8` elements.
            I8($arr<i8>),
            /// `u16` elements.
            U16($arr<u16>),
            /// `i16` elements.
            I16($arr<i16>),
            /// `f32` elements.
            F32($arr<f32>),
            /// `f64` elements.
            F64($arr<f64>),
        }

        impl $name {
            /// The element type.
            pub fn dtype(&self) -> DType {
                match self {
                    Self::U8(_) => DType::U8,
                    Self::I8(_) => DType::I8,
                    Self::U16(_) => DType::U16,
                    Self::I16(_) => DType::I16,
                    Self::F32(_) => DType::F32,
                    Self::F64(_) => DType::F64,
                }
            }

            /// The shape.
            pub fn dim(&self) -> $shape {
                match self {
                    Self::U8(a) => a.dim(),
                    Self::I8(a) => a.dim(),
                    Self::U16(a) => a.dim(),
                    Self::I16(a) => a.dim(),
                    Self::F32(a) => a.dim(),
                    Self::F64(a) => a.dim(),
                }
            }

            /// The number of elements.
            pub fn len(&self) -> usize {
                match self {
                    Self::U8(a) => a.len(),
                    Self::I8(a) => a.len(),
                    Self::U16(a) => a.len(),
                    Self::I16(a) => a.len(),
                    Self::F32(a) => a.len(),
                    Self::F64(a) => a.len(),
                }
            }

            /// Whether there are no elements.
            pub fn is_empty(&self) -> bool {
                self.len() == 0
            }

            /// A copy of the data converted to `f64`.
            pub fn to_f64(&self) -> $arr<f64> {
                match self {
                    Self::U8(a) => a.mapv(f64::from),
                    Self::I8(a) => a.mapv(f64::from),
                    Self::U16(a) => a.mapv(f64::from),
                    Self::I16(a) => a.mapv(f64::from),
                    Self::F32(a) => a.mapv(f64::from),
                    Self::F64(a) => a.clone(),
                }
            }
        }

        impl From<$arr<u8>> for $name { fn from(a: $arr<u8>) -> Self { Self::U8(a) } }
        impl From<$arr<i8>> for $name { fn from(a: $arr<i8>) -> Self { Self::I8(a) } }
        impl From<$arr<u16>> for $name { fn from(a: $arr<u16>) -> Self { Self::U16(a) } }
        impl From<$arr<i16>> for $name { fn from(a: $arr<i16>) -> Self { Self::I16(a) } }
        impl From<$arr<f32>> for $name { fn from(a: $arr<f32>) -> Self { Self::F32(a) } }
        impl From<$arr<f64>> for $name { fn from(a: $arr<f64>) -> Self { Self::F64(a) } }
    };
}

#[rustfmt::skip]
dyn_array!(
    /// A 1-D array with any of the element types in [`DType`].
    DynArray1, Array1, usize
);
#[rustfmt::skip]
dyn_array!(
    /// A 2-D array with any of the element types in [`DType`].
    DynArray2, Array2, (usize, usize)
);
