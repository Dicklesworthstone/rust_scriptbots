//! Completed-match recovery for the two independent tournament executions.
//!
//! Only atomically published records can be reused. A match interrupted before
//! publication starts again from its frozen inputs; pending files are never
//! promoted or interpreted as scientific results.

use super::{MatchPlan, MatchRunReport, PreparedTournament, TournamentError, TournamentSpec};
use crate::BuildProvenanceV0;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

const MAX_RECORD_BYTES: u64 = 8 * 1024 * 1024;
const MAX_PENDING_FILES: usize = 1_024;
const MANIFEST: &str = "manifest.json";
const LOCK: &str = "writer.lock";
const MANIFEST_SCHEMA: &str = "scriptbots.tournament-resume.v3";
const COMPLETED_MATCH_SCHEMA: &str = "scriptbots.tournament-completed-match.v3";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Pass {
    Primary,
    Verification,
}

impl Pass {
    const fn label(self) -> &'static str {
        match self {
            Self::Primary => "primary",
            Self::Verification => "verification",
        }
    }

    fn filename(self, match_id: u64) -> String {
        format!("{}-{match_id:016x}.json", self.label())
    }
}

#[derive(Serialize)]
struct Identity<'a> {
    schema: &'static str,
    specification: &'a super::leaderboard::TournamentSpecFile,
    executed_specification: &'a TournamentSpec,
    resolved_config: &'a scriptbots_core::ScriptBotsConfig,
    build: &'a BuildProvenanceV0,
    executable_digest: String,
    protocol_digest: &'a str,
    config_digest: &'a str,
    smoke: bool,
    independent_verification: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompletedMatch {
    schema: String,
    journal_digest: String,
    pass: Pass,
    report: MatchRunReport,
    checksum: String,
}

impl CompletedMatch {
    fn checksum(&self, path: &Path) -> Result<String, TournamentError> {
        let bytes =
            serde_json::to_vec(&(&self.schema, &self.journal_digest, self.pass, &self.report))
                .map_err(|error| refusal(path, error))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }
}

/// Owns the filesystem writer lease for one exact tournament.
pub(super) struct Journal {
    directory: PathBuf,
    lease: File,
    digest: String,
    config_digest: String,
    retained: BTreeSet<(Pass, u64)>,
}

impl Journal {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn open(
        directory: &Path,
        prepared: &PreparedTournament,
        specification: &super::leaderboard::TournamentSpecFile,
        executed_specification: &TournamentSpec,
        build: &BuildProvenanceV0,
        protocol_digest: &str,
        config_digest: &str,
        smoke: bool,
        independent_verification: bool,
    ) -> Result<Self, TournamentError> {
        fs::create_dir_all(directory).map_err(|error| refusal(directory, error))?;
        let metadata =
            fs::symlink_metadata(directory).map_err(|error| refusal(directory, error))?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err(refusal(
                directory,
                "resume directory must be a real directory",
            ));
        }
        let directory = directory
            .canonicalize()
            .map_err(|error| refusal(directory, error))?;
        let lock_path = directory.join(LOCK);
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        protect_open(&mut options);
        let lease = options
            .open(&lock_path)
            .map_err(|error| refusal(&lock_path, error))?;
        verify_file(&lease, &lock_path)?;
        lease
            .try_lock()
            .map_err(|error| refusal(&lock_path, format!("writer lease unavailable: {error}")))?;
        verify_file(&lease, &lock_path)?;

        // An incomplete build stamp is allowed for smoke runs. Binding the executable
        // prevents differently compiled unknown-source binaries from sharing results.
        // Full publication keeps its separate clean-build gate.
        let identity = Identity {
            schema: MANIFEST_SCHEMA,
            specification,
            executed_specification,
            resolved_config: prepared.config(),
            build,
            executable_digest: executable_digest()?,
            protocol_digest,
            config_digest,
            smoke,
            independent_verification,
        };
        let manifest = serde_json::to_vec(&identity).map_err(|error| refusal(&directory, error))?;
        if manifest.len() as u64 > MAX_RECORD_BYTES {
            return Err(refusal(
                &directory,
                "resume manifest exceeds its byte limit",
            ));
        }
        let journal = Self {
            directory,
            lease,
            digest: blake3::hash(&manifest).to_hex().to_string(),
            config_digest: config_digest.to_owned(),
            retained: BTreeSet::new(),
        };
        let manifest_path = journal.directory.join(MANIFEST);
        let manifest_exists = match fs::symlink_metadata(&manifest_path) {
            Ok(_) => true,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => return Err(refusal(&manifest_path, error)),
        };
        if manifest_exists && read_bounded(&manifest_path)? != manifest {
            return Err(refusal(
                &manifest_path,
                "saved tournament recovery schema, inputs or executable differ; use the original specification, configuration and binary or a new resume directory",
            ));
        }

        let expected: BTreeMap<_, _> = [Pass::Primary, Pass::Verification]
            .into_iter()
            .filter(|pass| *pass == Pass::Primary || independent_verification)
            .flat_map(|pass| {
                prepared
                    .plans
                    .iter()
                    .map(move |plan| (pass.filename(plan.match_id.0), (pass, plan)))
            })
            .collect();
        let mut journal = journal;
        let mut pending_count = 0;
        for entry in
            fs::read_dir(&journal.directory).map_err(|error| refusal(&journal.directory, error))?
        {
            let entry = entry.map_err(|error| refusal(&journal.directory, error))?;
            let name = entry.file_name();
            let name = name
                .to_str()
                .ok_or_else(|| refusal(&entry.path(), "non-UTF-8 journal filename"))?;
            if name == MANIFEST || name == LOCK {
                continue;
            }
            if name.starts_with("pending-") && name.ends_with(".json") {
                let metadata = fs::symlink_metadata(entry.path())
                    .map_err(|error| refusal(&entry.path(), error))?;
                pending_count += 1;
                if !metadata.is_file()
                    || metadata.file_type().is_symlink()
                    || pending_count > MAX_PENDING_FILES
                {
                    return Err(refusal(
                        &entry.path(),
                        "invalid or excessive interrupted journal writes",
                    ));
                }
                // Preserve interrupted bytes without promoting them. Only the final
                // per-pass filename proves a completed publication.
                continue;
            }
            let Some((pass, plan)) = expected.get(name) else {
                if name.starts_with("primary-") || name.starts_with("verification-") {
                    return Err(refusal(&entry.path(), "unplanned journal record"));
                }
                // Final artifacts may share this directory or live beneath it.
                // Only names reserved by the journal can supply completed work;
                // unrelated files and subdirectories are never read or changed.
                continue;
            };
            if !manifest_exists {
                return Err(refusal(
                    &entry.path(),
                    "completed match has no committed journal manifest",
                ));
            }
            journal.read(*pass, plan, prepared.ticks, prepared.config())?;
            journal.retained.insert((*pass, plan.match_id.0));
        }
        if !manifest_exists {
            journal.publish(&manifest_path, &manifest)?;
        }
        Ok(journal)
    }

    pub(super) fn run(
        &self,
        prepared: &PreparedTournament,
        pass: Pass,
        jobs: usize,
    ) -> Result<Vec<MatchRunReport>, TournamentError> {
        tracing::info!(
            target: "scriptbots::tournament::resume",
            pass = pass.label(),
            directory = %self.directory.display(),
            retained = self.retained.iter().filter(|(saved_pass, _)| *saved_pass == pass).count(),
            planned = prepared.plans.len(),
            "resuming completed tournament matches"
        );
        prepared.run_with(jobs, &|plan| {
            if self.retained.contains(&(pass, plan.match_id.0)) {
                return self.read(pass, plan, prepared.ticks, prepared.config());
            }
            let report =
                super::run_match(plan, prepared.ticks, prepared.closed, prepared.config())?;
            let path = self.directory.join(pass.filename(plan.match_id.0));
            validate_report(
                &report,
                plan,
                prepared.ticks,
                prepared.config(),
                &self.config_digest,
                &path,
            )?;
            let mut record = CompletedMatch {
                schema: COMPLETED_MATCH_SCHEMA.to_owned(),
                journal_digest: self.digest.clone(),
                pass,
                report,
                checksum: String::new(),
            };
            record.checksum = record.checksum(&path)?;
            let bytes = serde_json::to_vec(&record).map_err(|error| refusal(&path, error))?;
            if bytes.len() as u64 > MAX_RECORD_BYTES {
                return Err(refusal(&path, "completed match exceeds its byte limit"));
            }
            self.publish(&path, &bytes)?;
            tracing::info!(
                target: "scriptbots::tournament::resume",
                pass = pass.label(),
                match_id = plan.match_id.0,
                ticks = prepared.ticks,
                path = %path.display(),
                "completed match committed before starting another match"
            );
            Ok(record.report)
        })
    }

    fn read(
        &self,
        pass: Pass,
        plan: &MatchPlan,
        ticks: u64,
        config: &scriptbots_core::ScriptBotsConfig,
    ) -> Result<MatchRunReport, TournamentError> {
        let path = self.directory.join(pass.filename(plan.match_id.0));
        let bytes = read_bounded(&path)?;
        let record: CompletedMatch =
            serde_json::from_slice(&bytes).map_err(|error| refusal(&path, error))?;
        if record.schema != COMPLETED_MATCH_SCHEMA
            || record.journal_digest != self.digest
            || record.pass != pass
            || record.checksum != record.checksum(&path)?
            || serde_json::to_vec(&record).map_err(|error| refusal(&path, error))? != bytes
        {
            return Err(refusal(
                &path,
                "completed match identity, checksum or canonical encoding differs",
            ));
        }
        validate_report(
            &record.report,
            plan,
            ticks,
            config,
            &self.config_digest,
            &path,
        )?;
        Ok(record.report)
    }

    fn publish(&self, path: &Path, bytes: &[u8]) -> Result<(), TournamentError> {
        verify_file(&self.lease, &self.directory.join(LOCK))?;
        match fs::symlink_metadata(path) {
            Ok(_) => {
                return Err(refusal(
                    path,
                    "refusing to replace an existing committed journal file",
                ));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(refusal(path, error)),
        }
        let temporary = self
            .directory
            .join(format!("pending-{:032x}.json", rand::random::<u128>()));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        protect_open(&mut options);
        let mut file = options
            .open(&temporary)
            .map_err(|error| refusal(&temporary, error))?;
        file.write_all(bytes)
            .and_then(|()| file.sync_all())
            .map_err(|error| refusal(&temporary, error))?;
        fs::rename(&temporary, path).map_err(|error| refusal(path, error))?;
        #[cfg(unix)]
        File::open(&self.directory)
            .and_then(|directory| directory.sync_all())
            .map_err(|error| refusal(&self.directory, error))?;
        Ok(())
    }
}

fn refusal(path: &Path, reason: impl std::fmt::Display) -> TournamentError {
    TournamentError::Resume {
        path: path.to_path_buf(),
        reason: reason.to_string(),
    }
}

fn protect_open(options: &mut OpenOptions) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(not(unix))]
    let _ = options;
}

fn verify_file(file: &File, path: &Path) -> Result<(), TournamentError> {
    let opened = file.metadata().map_err(|error| refusal(path, error))?;
    let named = fs::symlink_metadata(path).map_err(|error| refusal(path, error))?;
    if !opened.is_file() || !named.is_file() || named.file_type().is_symlink() {
        return Err(refusal(
            path,
            "journal entries must be regular non-symlink files",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if opened.dev() != named.dev() || opened.ino() != named.ino() || opened.nlink() != 1 {
            return Err(refusal(
                path,
                "journal file identity changed or is multiply linked",
            ));
        }
    }
    Ok(())
}

fn read_bounded(path: &Path) -> Result<Vec<u8>, TournamentError> {
    let mut options = OpenOptions::new();
    options.read(true);
    protect_open(&mut options);
    let file = options.open(path).map_err(|error| refusal(path, error))?;
    verify_file(&file, path)?;
    let length = file.metadata().map_err(|error| refusal(path, error))?.len();
    if length > MAX_RECORD_BYTES {
        return Err(refusal(path, "journal file exceeds its byte limit"));
    }
    let mut bytes = Vec::new();
    file.take(MAX_RECORD_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| refusal(path, error))?;
    if bytes.len() as u64 > MAX_RECORD_BYTES {
        return Err(refusal(path, "journal file grew beyond its byte limit"));
    }
    Ok(bytes)
}

fn executable_digest() -> Result<String, TournamentError> {
    let path =
        std::env::current_exe().map_err(|error| refusal(Path::new("current executable"), error))?;
    let mut file = File::open(&path).map_err(|error| refusal(&path, error))?;
    let mut hash = blake3::Hasher::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(|error| refusal(&path, error))?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(hash.finalize().to_hex().to_string())
}

fn validate_report(
    report: &MatchRunReport,
    plan: &MatchPlan,
    ticks: u64,
    config: &scriptbots_core::ScriptBotsConfig,
    config_digest: &str,
    path: &Path,
) -> Result<(), TournamentError> {
    super::validate_final_world_digest(&report.final_world_digest, ticks)
        .map_err(|reason| refusal(path, reason))?;
    super::validate_report_behavior_coverage(report).map_err(|reason| refusal(path, reason))?;
    if config.archive_enabled {
        if report.behavior_coverage.len() != plan.cohort.len()
            || report
                .behavior_coverage
                .values()
                .any(|evidence| !evidence.matches_config(config))
        {
            return Err(refusal(
                path,
                "retained behavioral coverage is missing or disagrees with the configured observer",
            ));
        }
    } else if !report.behavior_coverage.is_empty() {
        return Err(refusal(
            path,
            "disabled behavioral coverage has retained observation evidence",
        ));
    }
    let outcome = &report.outcome;
    let families: BTreeSet<_> = plan.cohort.keys().collect();
    let names: BTreeSet<_> = plan.cohort.keys().map(|family| family.as_str()).collect();
    if &report.plan != plan
        || report.config_digest != config_digest
        || outcome.match_id != plan.match_id
        || outcome.seed != plan.seed
        || outcome.ticks_run != ticks
        || outcome.spawn_order_index != plan.spawn_order_index
        || outcome.spawn_order != plan.spawn_order
        || outcome
            .per_family
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
            != names
        || report
            .initial_brain_source_scalars
            .keys()
            .collect::<BTreeSet<_>>()
            != families
        || report
            .initial_genome_digests
            .keys()
            .collect::<BTreeSet<_>>()
            != families
        || report
            .initial_mutation_rates
            .keys()
            .collect::<BTreeSet<_>>()
            != families
        || report
            .agents_final
            .keys()
            .any(|family| !plan.cohort.contains_key(family))
    {
        return Err(refusal(
            path,
            "completed match disagrees with its planned inputs or family matrix",
        ));
    }
    let attributed = report
        .agents_final
        .values()
        .try_fold(0_usize, |sum, count| sum.checked_add(*count))
        .ok_or_else(|| refusal(path, "retained final population overflows"))?;
    let total = report.total_agents_final;
    if attributed > total {
        return Err(refusal(
            path,
            "attributed population exceeds the retained total population",
        ));
    }
    for family in &plan.spawn_order {
        let cell = &outcome.per_family[family.as_str()];
        let count = report.agents_final.get(family).copied().unwrap_or(0);
        let share = if total == 0 {
            0.0
        } else {
            count as f64 / total as f64
        };
        let genome = &report.initial_genome_digests[family];
        let rates = &report.initial_mutation_rates[family];
        if cell.survival_share.to_bits() != share.to_bits()
            || !cell.biomass_share.is_finite()
            || !(0.0..=1.0).contains(&cell.biomass_share)
            || !cell.mean_lineage_depth.is_finite()
            || cell.mean_lineage_depth < 0.0
            || cell.mean_lineage_depth > f64::from(cell.max_lineage_depth)
            || cell
                .extinct_at
                .is_some_and(|tick| tick == 0 || tick > ticks)
            || cell
                .novelty_coverage
                .is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value))
            || (count == 0
                && (cell.mean_lineage_depth != 0.0
                    || cell.max_lineage_depth != 0
                    || cell.biomass_share != 0.0))
            || report.initial_brain_source_scalars[family] == 0
            || genome.len() != blake3::OUT_LEN * 2
            || !genome
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            || rates.len() != plan.cohort[family]
            || rates.iter().any(|rate| {
                !rate.primary.is_finite()
                    || rate.primary < 0.0
                    || !rate.secondary.is_finite()
                    || rate.secondary < 0.0
            })
        {
            return Err(refusal(
                path,
                format!("invalid retained scientific result for {}", family.as_str()),
            ));
        }
    }
    Ok(())
}
