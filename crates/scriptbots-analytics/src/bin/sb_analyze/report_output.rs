//! Stage report and table exports without overwriting their input evidence.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

#[cfg(test)]
use scriptbots_storage::evidence_output::database_entries;
use scriptbots_storage::evidence_output::destinations;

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
