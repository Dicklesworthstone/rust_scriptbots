//! Measure the logical file lengths of a recording while its writer is active.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;

use crate::{STORAGE_SIDECAR_SUFFIXES, StorageFileIdentity, storage_file_has_multiple_links};

// Sidecars used by the pinned FrankenSQLite namespace, WAL, and first-open
// migration writers. Keep the new-database reservation policy independent.
const ENGINE_SUFFIXES: &[&str] = &[
    ".fsqlite-shm",
    ".fsqlite-migration-state",
    ".fsqlite-migration-state.tmp",
    "-fsqlite-ns-gate",
    "-fsqlite-ns-use",
    "-wal-cert",
    "-wal-cert-head",
    "-wal-fec.lock",
    #[cfg(windows)]
    "-wal-lock-shared",
    #[cfg(windows)]
    "-wal-lock-reserved",
    #[cfg(windows)]
    "-wal-lock-pending",
];

const SEGMENTS: &str = "-wal-seg-*";
const FEC_STAGING: &str = "-wal-fec.tmp.*";

/// One observation of the database and its recognized engine sidecars.
#[derive(Debug, PartialEq, Eq)]
pub struct RecordingFootprint {
    /// Primary database file length.
    pub database_bytes: u64,
    /// Logical bytes by sidecar suffix. Dynamic files are grouped under
    /// `-wal-seg-*` and `-wal-fec.tmp.*`.
    pub sidecars: BTreeMap<&'static str, u64>,
    /// Sum of the database and sidecar lengths in this observation.
    pub total_bytes: u64,
}

fn add_bytes(sum: &mut u64, bytes: u64) -> io::Result<()> {
    *sum = sum.checked_add(bytes).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "recording byte count overflow")
    })?;
    Ok(())
}

/// The actual FEC writer appends two canonical unsigned decimals. The legacy
/// path produced by replacing a filename extension can be shared by unrelated
/// databases and is not created by this writer.
fn fec_staging(suffix: &[u8]) -> bool {
    let Some(ids) = suffix.strip_prefix(b"-wal-fec.tmp.") else {
        return false;
    };
    let Some((pid, counter)) = std::str::from_utf8(ids)
        .ok()
        .and_then(|s| s.split_once('.'))
    else {
        return false;
    };
    let decimal = |s: &str| {
        !s.is_empty() && (s == "0" || !s.starts_with('0')) && s.bytes().all(|b| b.is_ascii_digit())
    };
    decimal(pid)
        && pid.parse::<u32>().is_ok_and(|pid| pid != 0)
        && decimal(counter)
        && counter.parse::<usize>().is_ok()
}

fn wal_segment(suffix: &[u8]) -> bool {
    suffix.strip_prefix(b"-wal-seg-").is_some_and(|epoch| {
        epoch.len() == 16
            && epoch
                .iter()
                .all(|&b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

/// Read file metadata without opening, locking or modifying the database.
/// The directory is scanned once. Ordinary WAL segments use constant memory.
/// The writer may create, rename or remove files during the observation.
///
/// # Errors
///
/// Fails if the primary file is missing, a recognized component cannot be
/// inspected or is not a regular file, or an engine-generated segment name is ambiguous.
pub fn measure(database: &Path) -> io::Result<RecordingFootprint> {
    let primary = regular_file(database)?;
    let database_bytes = primary.len();
    let mut sidecars = BTreeMap::new();
    // Only multiply-linked files need remembered identities. A group choice
    // is deterministic even if aliases appear in a different directory order.
    let mut linked = BTreeMap::new();
    if let Some(identity) = linked_identity(&primary) {
        linked.insert(identity, (None, database_bytes));
    }
    let mut observe = |path: &Path, group: &'static str| -> io::Result<()> {
        let metadata = match regular_file(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error),
        };
        if let Some(identity) = linked_identity(&metadata) {
            let entry = linked
                .entry(identity)
                .or_insert((Some(group), metadata.len()));
            entry.0 = entry.0.min(Some(group));
            return Ok(());
        }
        add_bytes(sidecars.entry(group).or_default(), metadata.len())
    };
    for suffix in STORAGE_SIDECAR_SUFFIXES
        .into_iter()
        .chain(ENGINE_SUFFIXES.iter().copied())
    {
        let mut path = database.as_os_str().to_owned();
        path.push(suffix);
        observe(Path::new(&path), suffix)?;
    }
    let database = fs::canonicalize(database)?;
    let filename = database
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "database has no file name"))?;
    let parent = database
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "database has no parent"))?;
    // parallel_wal::segment_path uses lossy UTF-8; wal_fec retains native
    // path bytes. Detect collisions rather than charging a sibling's segment.
    let segment_stem = filename.to_string_lossy();
    let ambiguous_name_possible = segment_stem.contains(char::REPLACEMENT_CHARACTER);
    let mut ambiguous_name = false;
    let mut found_segment = false;
    for entry in fs::read_dir(parent)? {
        let entry = entry?;
        let name = entry.file_name();
        if ambiguous_name_possible && name != filename && name.to_string_lossy() == segment_stem {
            ambiguous_name = true;
        }
        let bytes = name.as_encoded_bytes();
        if bytes
            .strip_prefix(segment_stem.as_bytes())
            .is_some_and(wal_segment)
        {
            found_segment = true;
            observe(&entry.path(), SEGMENTS)?;
        } else if bytes
            .strip_prefix(filename.as_encoded_bytes())
            .is_some_and(fec_staging)
        {
            observe(&entry.path(), FEC_STAGING)?;
        }
    }
    if ambiguous_name && found_segment {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "WAL segment prefix matches multiple database names",
        ));
    }
    for (group, bytes) in linked.into_values() {
        if let Some(group) = group {
            add_bytes(sidecars.entry(group).or_default(), bytes)?;
        }
    }
    let mut total_bytes = database_bytes;
    for &bytes in sidecars.values() {
        add_bytes(&mut total_bytes, bytes)?;
    }
    Ok(RecordingFootprint {
        database_bytes,
        sidecars,
        total_bytes,
    })
}

fn linked_identity(metadata: &fs::Metadata) -> Option<StorageFileIdentity> {
    if !storage_file_has_multiple_links(metadata) {
        return None;
    }
    let identity = StorageFileIdentity::from_metadata(metadata);
    #[cfg(windows)]
    if matches!(
        identity,
        StorageFileIdentity::Windows { volume: None, .. }
            | StorageFileIdentity::Windows { index: None, .. }
    ) {
        // An incomplete identity cannot establish that two names alias one file.
        return None;
    }
    Some(identity)
}

fn regular_file(path: &Path) -> io::Result<fs::Metadata> {
    let metadata = fs::symlink_metadata(path).map_err(|error| {
        io::Error::new(error.kind(), format!("inspect {}: {error}", path.display()))
    })?;
    if !metadata.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected a regular recording file at {}", path.display()),
        ));
    }
    Ok(metadata)
}
