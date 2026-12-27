//! Ordered headers of mixed types, for text formats whose fields map directly
//! to name–value pairs (GMRT and SPOTLIGHT headers).

/// One header value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// An absent value (`NA` in the file).
    None,
    /// A flag.
    Bool(bool),
    /// An integer.
    Int(i64),
    /// A real number.
    Float(f64),
    /// Text.
    Str(String),
    /// A list of words.
    StrList(Vec<String>),
    /// A list of flags (an antenna mask).
    BoolList(Vec<bool>),
    /// A list of real numbers.
    FloatList(Vec<f64>),
    /// Named real numbers.
    Map(Vec<(String, f64)>),
    /// A list of named real numbers, such as the beams of a SPOTLIGHT header.
    MapList(Vec<Vec<(String, f64)>>),
}

/// Name–value pairs in the order they were read or set.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Record {
    /// The fields, in order.
    pub fields: Vec<(String, Value)>,
}

impl Record {
    /// The value of `key`.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Set `key`, keeping its position if it is already there.
    pub fn set(&mut self, key: &str, value: Value) {
        match self.fields.iter_mut().find(|(k, _)| k == key) {
            Some((_, v)) => *v = value,
            None => self.fields.push((key.to_string(), value)),
        }
    }

    /// The value of `key` as a float.
    pub fn f64(&self, key: &str) -> Option<f64> {
        match self.get(key)? {
            Value::Float(v) => Some(*v),
            Value::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    /// The value of `key` as an integer.
    pub fn i64(&self, key: &str) -> Option<i64> {
        match self.get(key)? {
            Value::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// The value of `key` as text.
    pub fn str(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            Value::Str(v) => Some(v),
            _ => None,
        }
    }
}
