//! Measure the logical file lengths of a recording while its writer is active.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;

use crate::STORAGE_SIDECAR_SUFFIXES;

/// One observation of the database and its recognized engine sidecars.
#[derive(Debug, PartialEq, Eq)]
pub struct RecordingFootprint {
    /// Primary database file length.
    pub database_bytes: u64,
    /// File length for each present engine sidecar, keyed by its suffix.
    pub sidecars: BTreeMap<&'static str, u64>,
    /// Sum of the database and sidecar lengths in this observation.
    pub total_bytes: u64,
}

/// Read file metadata without opening, locking or modifying the database.
///
/// The writer may grow, remove or create files during this observation. The
/// sizes are logical file lengths, so sparse files can use fewer disk blocks.
///
/// # Errors
///
/// Fails if the primary file is missing, if a present component is not a
/// regular file, or if a component cannot be inspected.
pub fn measure(database: &Path) -> io::Result<RecordingFootprint> {
    let database_bytes = regular_file_len(database)?;
    let mut total_bytes = database_bytes;
    let mut sidecars = BTreeMap::new();
    for suffix in STORAGE_SIDECAR_SUFFIXES {
        let mut path = database.as_os_str().to_owned();
        path.push(suffix);
        let bytes = match regular_file_len(Path::new(&path)) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        total_bytes = total_bytes.checked_add(bytes).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "recording byte count overflow")
        })?;
        sidecars.insert(suffix, bytes);
    }
    Ok(RecordingFootprint { database_bytes, sidecars, total_bytes })
}

fn regular_file_len(path: &Path) -> io::Result<u64> {
    let metadata = fs::symlink_metadata(path).map_err(|error| {
        io::Error::new(error.kind(), format!("inspect {}: {error}", path.display()))
    })?;
    if !metadata.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData,
            format!("expected a regular recording file at {}", path.display())));
    }
    Ok(metadata.len())
}
