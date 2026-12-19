//! Shared helpers for the integration tests.

use std::path::PathBuf;

/// The test files from the Python priwo (`tests/data` in
/// <https://github.com/astrogewgaw/priwo>).
///
/// Set `PRIWO_TEST_DATA` to that directory. Otherwise a Python priwo checkout
/// next to this one is used (`../../py/priwo/tests/data`).
#[allow(dead_code)]
pub fn data(name: &str) -> PathBuf {
    let dir = std::env::var_os("PRIWO_TEST_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../py/priwo/tests/data")
        });
    let path = dir.join(name);
    assert!(
        path.exists(),
        "missing test file {}; set PRIWO_TEST_DATA to Python priwo's tests/data",
        path.display()
    );
    path
}

/// A test file kept in this repository's `tests/data` (files the Python
/// priwo does not have; see `tests/data/README.md`).
#[allow(dead_code)]
pub fn local_data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}
