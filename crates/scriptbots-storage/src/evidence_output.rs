//! Destination checks shared by evidence-backed exports.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

fn entry_path(path: &Path) -> io::Result<PathBuf> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "expected a file path"))?;
    let mut directory = parent.unwrap_or(Path::new("."));
    let mut missing = Vec::new();
    loop {
        match directory.canonicalize() {
            Ok(mut resolved) => {
                if !resolved.is_dir() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "report parent must be a directory",
                    ));
                }
                for component in missing.iter().rev() {
                    resolved.push(component);
                }
                return Ok(resolved.join(name));
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                // Do not treat a dangling directory symlink as a new directory.
                match fs::symlink_metadata(directory) {
                    Ok(_) => return Err(error),
                    Err(missing_error) if missing_error.kind() == io::ErrorKind::NotFound => {}
                    Err(other) => return Err(other),
                }
                let component = directory.file_name().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "unresolved report directory")
                })?;
                missing.push(component.to_owned());
                directory = directory
                    .parent()
                    .filter(|parent| !parent.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
            }
            Err(error) => return Err(error),
        }
    }
}

/// Add a database, its manifest and its engine sidecars to a set of evidence paths.
pub fn database_entries(path: &Path, protected: &mut Vec<PathBuf>) {
    protected.push(path.to_owned());
    protected.push(path.with_extension("manifest.json"));
    for suffix in crate::STORAGE_SIDECAR_SUFFIXES.into_iter().chain([
        ".scriptbots-writer.lock",
        "-fsqlite-ns-gate",
        "-fsqlite-ns-use",
    ]) {
        let mut name = path.as_os_str().to_owned();
        name.push(suffix);
        protected.push(name.into());
    }
}

fn collision(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "report destination {} conflicts with input evidence or another report",
            path.display()
        ),
    )
}

fn same_entry(left: &Path, right: &Path, left_exists: bool) -> io::Result<bool> {
    if left == right {
        return Ok(true);
    }
    if left_exists {
        // The caller checks exact file identities for existing destinations.
        return Ok(false);
    }
    // An absent SQLite sidecar has no identity to compare. Reserve alternate
    // case spellings in the same directory, including case-folding mounts.
    let folded = |p: &Path| {
        p.file_name()
            .and_then(|s| s.to_str())
            .map(str::to_lowercase)
    };
    match (folded(left), folded(right)) {
        (Some(a), Some(b)) if a == b => {
            match same_file::is_same_file(
                left.parent().expect("absolute file entry"),
                right.parent().expect("absolute file entry"),
            ) {
                Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
                result => result,
            }
        }
        _ => Ok(false),
    }
}

// Resolve link targets even when the last component is absent. Creating that
// component could otherwise turn a dangling database sidecar into a live one.
fn include_link_targets(protected: &mut Vec<PathBuf>) -> io::Result<()> {
    let mut index = 0;
    while index < protected.len() {
        let path = &protected[index];
        index += 1;
        match fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                let target = path
                    .parent()
                    .expect("absolute entry")
                    .join(fs::read_link(path)?);
                match entry_path(&target) {
                    Ok(entry) if !protected.contains(&entry) => protected.push(entry),
                    Ok(_) => {}
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error),
                }
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn regular_entry_exists(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_file() => Ok(true),
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "report destination {} must be a regular file or a new path",
                path.display()
            ),
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

/// Resolve and check every output before creating a directory or publishing an artifact.
/// Each result identifies the directory entry and whether it was already a regular file.
pub fn destinations(
    outputs: &[&Path],
    databases: &[PathBuf],
    spec: Option<&Path>,
) -> io::Result<Vec<(PathBuf, bool)>> {
    if outputs.is_empty() {
        return Ok(Vec::new());
    }
    let mut protected = Vec::new();
    if let Some(path) = spec {
        protected.push(entry_path(path)?);
        protected.push(path.canonicalize()?);
    }
    for path in databases {
        // A cohort can override the positional database for every member.
        // Reserve its name too, even when that unused file does not yet exist.
        let entry = match entry_path(path) {
            Ok(entry) => entry,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        database_entries(&entry, &mut protected);
        match path.canonicalize() {
            Ok(resolved) if resolved != entry => database_entries(&resolved, &mut protected),
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }

    include_link_targets(&mut protected)?;
    let mut destinations = Vec::with_capacity(outputs.len());
    for &path in outputs {
        let output = entry_path(path)?;
        let exists = regular_entry_exists(&output)?;
        for source in &protected {
            if same_entry(&output, source, exists)? {
                return Err(collision(path));
            }
            if exists {
                match fs::metadata(source) {
                    Ok(meta) if meta.is_file() && same_file::is_same_file(&output, source)? => {
                        return Err(collision(path));
                    }
                    Ok(_) => {}
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error),
                }
            }
            // Creating a directory named after an absent WAL, manifest or another
            // report is also destructive to the input/output contract.
            for ancestor in output
                .ancestors()
                .skip(1)
                .filter(|path| path.file_name().is_some())
            {
                if same_entry(ancestor, source, ancestor.exists())? {
                    return Err(collision(path));
                }
            }
            if source.starts_with(&output) {
                return Err(collision(path));
            }
        }
        protected.push(output.clone());
        destinations.push((output, exists));
    }
    Ok(destinations)
}
