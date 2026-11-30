//! Stage report and table exports without overwriting their input evidence.

use std::fs;
use std::io::{self, Write};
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

fn database_entries(path: &Path, protected: &mut Vec<PathBuf>) {
    protected.push(path.to_owned());
    protected.push(path.with_extension("manifest.json"));
    for suffix in scriptbots_storage::STORAGE_SIDECAR_SUFFIXES
        .into_iter()
        .chain([".scriptbots-writer.lock"])
    {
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

fn destinations(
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

/// Check the whole destination set before analysis, directory creation or export.
pub(super) fn preflight(
    outputs: &[&Path],
    databases: &[PathBuf],
    spec: Option<&Path>,
) -> io::Result<()> {
    destinations(outputs, databases, spec).map(|_| ())
}

fn publish_with(
    outputs: &[&Path],
    databases: &[PathBuf],
    spec: Option<&Path>,
    mut write: impl FnMut(usize, &mut fs::File) -> io::Result<()>,
) -> io::Result<()> {
    let destinations = destinations(outputs, databases, spec)?;
    let mut staged = Vec::with_capacity(destinations.len());
    for (index, (output, exists)) in destinations.into_iter().enumerate() {
        let parent = output.parent().expect("absolute file entry has a parent");
        fs::create_dir_all(parent)?;
        let mut file = tempfile::NamedTempFile::new_in(parent)?;
        write(index, file.as_file_mut())?;
        file.as_file().sync_all()?;
        staged.push((file, output, exists));
    }

    for (file, output, exists) in staged {
        if exists {
            file.persist(&output).map_err(|error| error.error)?;
        } else {
            file.persist_noclobber(&output)
                .map_err(|error| error.error)?;
        }
        #[cfg(unix)]
        fs::File::open(output.parent().expect("absolute file entry has a parent"))?.sync_all()?;
    }
    Ok(())
}

/// Stage every report before replacing any output. A failing verification still
/// publishes its complete verdict; a refused destination leaves prior bytes intact.
/// Existing unrelated regular reports may be replaced, as in the original CLI.
pub(super) fn publish(
    outputs: &[(&Path, &[u8])],
    databases: &[PathBuf],
    spec: Option<&Path>,
) -> io::Result<()> {
    let paths: Vec<_> = outputs.iter().map(|(path, _)| *path).collect();
    publish_with(&paths, databases, spec, |index, file| {
        file.write_all(outputs[index].1)
    })
}

/// Stream verified table artifacts through the same protected publication path.
/// The complete tables are never collected in memory to publish them.
pub(super) fn publish_files(outputs: &[(&Path, &Path)], databases: &[PathBuf]) -> io::Result<()> {
    let paths: Vec<_> = outputs.iter().map(|(path, _)| *path).collect();
    publish_with(&paths, databases, None, |index, file| {
        io::copy(&mut fs::File::open(outputs[index].1)?, file).map(|_| ())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protects_all_member_inputs_sidecars_and_existing_reports() {
        let dir = tempfile::tempdir().unwrap();
        let first = dir.path().join("first.sqlite");
        let second = dir.path().join("second.sqlite");
        let spec = dir.path().join("budget.json");
        for path in [&first, &second, &spec] {
            fs::write(path, b"original evidence").unwrap();
        }
        let inputs = [first, second.clone()];
        let report = dir.path().join("result.json");
        fs::write(&report, b"previous verdict").unwrap();
        let hard_link = dir.path().join("linked-report.json");
        fs::hard_link(&second, &hard_link).unwrap();

        let mut conflicts = Vec::new();
        database_entries(&second, &mut conflicts);
        conflicts.extend([spec.clone(), hard_link, report.clone()]);
        for conflict in conflicts {
            let before = fs::read(&conflict).ok();
            let result = publish(
                &[(&report, b"replacement"), (&conflict, b"bad")],
                &inputs,
                Some(&spec),
            );
            assert!(result.is_err(), "{}", conflict.display());
            assert_eq!(fs::read(&report).unwrap(), b"previous verdict");
            assert_eq!(fs::read(&conflict).ok(), before);
        }
        publish(&[(&report, b"complete verdict")], &inputs, Some(&spec)).unwrap();
        assert_eq!(fs::read(&report).unwrap(), b"complete verdict");
        assert_eq!(fs::read(&second).unwrap(), b"original evidence");
    }

    #[cfg(unix)]
    #[test]
    fn protects_symlinked_inputs_and_dangling_output_links() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("source.db");
        let linked = dir.path().join("alias.db");
        let dangling = dir.path().join("report.json");
        let missing = dir.path().join("missing");
        fs::write(&db, b"untouched").unwrap();
        symlink(&db, &linked).unwrap();
        symlink(&missing, &dangling).unwrap();
        let sidecar_target = dir.path().join("would-be-wal");
        symlink(&sidecar_target, dir.path().join("source.db-shm")).unwrap();
        let inputs = [linked];
        for dest in [
            sidecar_target.clone(),
            db.clone(),
            dir.path().join("source.db-wal"),
            dir.path().join("alias.db-wal"),
            dangling,
        ] {
            assert!(publish(&[(&dest, b"report")], &inputs, None).is_err());
        }
        assert_eq!(fs::read(&db).unwrap(), b"untouched");
        assert!(!missing.exists());
        assert!(!sidecar_target.exists());
    }

    #[test]
    fn rejects_all_destinations_before_creating_report_directories() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("source.db");
        fs::write(&db, b"input evidence").unwrap();
        let safe = dir.path().join("new/nested/report.json");
        let unsafe_parent = dir.path().join("source.db-wal");
        let unsafe_output = unsafe_parent.join("summary.json");
        let inputs = [db.clone()];
        assert!(
            publish(
                &[(&safe, b"first"), (&unsafe_output, b"second")],
                &inputs,
                None
            )
            .is_err()
        );
        assert!(!dir.path().join("new").exists());
        assert!(!unsafe_parent.exists());
        assert_eq!(fs::read(&db).unwrap(), b"input evidence");

        let nested = safe.join("child.json");
        for paths in [[&safe, &nested], [&nested, &safe]] {
            assert!(preflight(&paths.map(PathBuf::as_path), &inputs, None).is_err());
        }
        assert!(!dir.path().join("new").exists());
    }

    #[test]
    fn streamed_exports_stage_every_source_before_replacing_outputs() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("source.db");
        fs::write(&db, b"immutable input").unwrap();
        let source = dir.path().join("staged.csv");
        fs::write(&source, vec![0x5a; 131_073]).unwrap();
        let missing = dir.path().join("missing.arrow");
        let existing = dir.path().join("existing.csv");
        fs::write(&existing, b"previous export").unwrap();
        let fresh = dir.path().join("new/reports/export.csv");
        let inputs = [db.clone()];
        assert!(publish_files(&[(&existing, &source), (&fresh, &missing)], &inputs).is_err());
        assert_eq!(fs::read(&existing).unwrap(), b"previous export");
        assert!(!fresh.exists());

        publish_files(&[(&existing, &source), (&fresh, &source)], &inputs).unwrap();
        assert_eq!(fs::read(&existing).unwrap(), fs::read(&source).unwrap());
        assert_eq!(fs::read(&fresh).unwrap(), fs::read(&source).unwrap());
        assert_eq!(fs::read(&db).unwrap(), b"immutable input");
    }
}
