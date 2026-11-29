//! End-to-end tournament harness proofs (bd-16g.12.1).
//!
//! Every test drives real headless matches: byte-identical outcomes across invocations,
//! order assignments that change the grid but not the seed allocation, an open-world
//! qualifier that can never be lost, and the null-tournament bias probe.

use scriptbots_app::tournament::{
    EloRating, FamilyScore, MatchOutcome, MatchResult, OrderPolicy, PreparedTournament, RatingAxis,
    RatingError, RatingOptions, TournamentError, TournamentHarness, TournamentSpec,
    enforce_no_config_drift, plan, rate_reports, run_match, run_tournament,
    run_tournament_with_jobs,
};
use scriptbots_brain::BrainKind;
use scriptbots_core::ScriptBotsConfig;
use std::collections::HashMap;

const MLP_A: BrainKind = BrainKind::new("mlp-a");
const MLP_B: BrainKind = BrainKind::new("mlp-b");
const DWRAON: BrainKind = BrainKind::new("dwraon.baseline");

fn small_world() -> ScriptBotsConfig {
    ScriptBotsConfig {
        world_width: 480,
        world_height: 480,
        food_cell_size: 40,
        ..ScriptBotsConfig::default()
    }
}

fn two_family_spec(ticks: u64) -> TournamentSpec {
    TournamentSpec {
        families: vec![MLP_A, DWRAON],
        seeds: vec![42],
        ticks,
        cohort_size: 16,
        order_policy: OrderPolicy::BothAssignments,
        closed: true,
        config_layers: Vec::new(),
    }
}

fn coverage_world() -> ScriptBotsConfig {
    ScriptBotsConfig {
        archive_enabled: true,
        archive_interval: 2,
        archive_min_lifetime_ticks: 3,
        reproduction_attempt_chance: 0.0,
        archive_space: scriptbots_core::BehaviorSpaceV0 {
            version: scriptbots_core::map_elites::BEHAVIOR_SPACE_SCHEMA_VERSION_V0,
            axes: vec![
                scriptbots_core::map_elites::Axis::new(
                    "diet",
                    scriptbots_core::PhenotypeFeature::DietTendency,
                    (0.0, 1.0),
                    4,
                )
                .expect("valid configured behavior grid"),
            ],
        },
        ..small_world()
    }
}

#[test]
fn real_behavior_coverage_uses_configured_sampling_and_is_parallel_reproducible() {
    let spec = TournamentSpec {
        families: vec![MLP_A, MLP_B],
        seeds: vec![17, 29],
        cohort_size: 4,
        ..two_family_spec(4)
    };
    let config = coverage_world();
    let serial = run_tournament_with_jobs(&spec, &config, 1).expect("real coverage tournament");
    let parallel = run_tournament_with_jobs(&spec, &config, 3).expect("parallel coverage tournament");
    assert_eq!(
        serde_json::to_vec(&serial).unwrap(),
        serde_json::to_vec(&parallel).unwrap()
    );
    for report in &serial {
        assert_eq!(report.behavior_coverage.len(), 2);
        for family in &spec.families {
            let evidence = &report.behavior_coverage[family];
            assert_eq!(evidence.space, config.archive_space);
            assert_eq!(evidence.sample_interval_ticks, 2);
            assert_eq!(evidence.min_lifetime_ticks, 3);
            assert_eq!(evidence.sampled_boundaries, 2);
            // Tick two is sampled but its founders are too young. Tick four supplies
            // exactly one eligible observation from each of this arm's two founders.
            assert_eq!(evidence.eligible_observations, 2);
            assert_eq!(evidence.total_cells, 4);
            assert!((1..=2).contains(&evidence.occupied_cells));
            assert_eq!(
                report.outcome.per_family[family.as_str()].novelty_coverage,
                evidence.coverage()
            );
            assert!(evidence.coverage().is_some());
            assert!(evidence.unavailable_reason().is_none());
        }
    }
    let ratings = rate_reports(
        &serial,
        &RatingOptions {
            bootstrap_replicates: 0,
            ..RatingOptions::default()
        },
    )
    .expect("real observed coverage reaches rating reduction");
    if let scriptbots_app::tournament::AxisRatingOutcome::Undetermined { reason } =
        &ratings.axes[&RatingAxis::NoveltyCoverage]
    {
        // Equal observed coverage is a legitimate zero-variance result, distinct
        // from the formerly unconditional missing-data result.
        assert!(reason.contains("zero variance"), "{reason}");
    }

    for corruption in [
        "missing-arm",
        "missing-evidence",
        "unsupported-version",
        "different-grid",
        "wrong-score",
    ] {
        let mut invalid = serial.clone();
        let report = &mut invalid[0];
        let family = report.plan.spawn_order[0].clone();
        match corruption {
            "missing-arm" => {
                report.behavior_coverage.remove(&family);
                report.outcome.per_family.get_mut(family.as_str()).unwrap().novelty_coverage = None;
            }
            "missing-evidence" => report.behavior_coverage.clear(),
            "unsupported-version" => {
                report.behavior_coverage.get_mut(&family).unwrap().schema_version += 1;
            }
            "different-grid" => {
                for evidence in report.behavior_coverage.values_mut() {
                    evidence.space.axes[0].domain = (0.0, 2.0);
                }
            }
            "wrong-score" => {
                report.outcome.per_family.get_mut(family.as_str()).unwrap().novelty_coverage = Some(0.0);
            }
            _ => unreachable!(),
        }
        assert!(
            matches!(
                rate_reports(&invalid, &RatingOptions::default()),
                Err(RatingError::InvalidBehaviorCoverage { .. })
            ),
            "{corruption} must not supply a rating"
        );
    }
}

#[test]
fn disabled_or_unobserved_coverage_never_becomes_a_zero_measurement() {
    let spec = TournamentSpec {
        cohort_size: 4,
        ..two_family_spec(2)
    };
    for (name, config, expected_samples) in [
        (
            "disabled",
            ScriptBotsConfig {
                archive_enabled: false,
                ..coverage_world()
            },
            None,
        ),
        ("too-young", coverage_world(), Some(1)),
        (
            "before-first-boundary",
            ScriptBotsConfig {
                archive_interval: 3,
                archive_min_lifetime_ticks: 1,
                ..coverage_world()
            },
            Some(0),
        ),
    ] {
        let reports = run_tournament(&spec, &config).expect("bounded measurement fixture");
        for report in &reports {
            for family in &spec.families {
                assert_eq!(report.outcome.per_family[family.as_str()].novelty_coverage, None);
                if let Some(samples) = expected_samples {
                    let evidence = &report.behavior_coverage[family];
                    assert_eq!(evidence.sampled_boundaries, samples);
                    assert_eq!(evidence.eligible_observations, 0);
                    assert_eq!(evidence.occupied_cells, 0);
                    assert!(evidence.unavailable_reason().is_some());
                    assert!(report.outcome.warnings.iter().any(|warning| {
                        warning.contains(family.as_str())
                            && warning.contains("no eligible behavioral observations")
                    }));
                } else {
                    assert!(report.behavior_coverage.is_empty());
                }
            }
        }
        let ratings = rate_reports(&reports, &RatingOptions::default()).unwrap();
        assert!(
            matches!(
                &ratings.axes[&RatingAxis::NoveltyCoverage],
                scriptbots_app::tournament::AxisRatingOutcome::Undetermined { reason }
                    if reason.contains("absent or incomplete")
            ),
            "{name} cannot fabricate an observed zero"
        );
    }
}

mod recovery {
    use super::small_world;
    use scriptbots_app::{
        BuildProvenanceV0,
        tournament::{
            LeaderboardPipelineOutcome, MatchRunReport, PreparedTournament, TournamentError,
            TournamentSpecFile, execute_leaderboard_tournament, plan,
        },
    };
    use scriptbots_brain::BrainKind;
    use scriptbots_core::ScriptBotsConfig;
    use std::{collections::BTreeMap, fs, path::Path, time::SystemTime};

    type JournalSnapshot = BTreeMap<String, (Vec<u8>, SystemTime)>;

    fn specification() -> TournamentSpecFile {
        let mut spec =
            TournamentSpecFile::from_toml_str(include_str!("../../../tournament/spec.toml"))
                .expect("shipped tournament specification");
        spec.apply_cli_overrides(Some("mlp,dwraon"), Some("17,29"), Some(2), Some(8))
            .expect("bounded real two-family tournament");
        spec.parameters = None;
        spec
    }

    fn execute(
        spec: &TournamentSpecFile,
        config: &ScriptBotsConfig,
        build: &BuildProvenanceV0,
        jobs: usize,
        journal: Option<&Path>,
        output: Option<&Path>,
    ) -> Result<LeaderboardPipelineOutcome, TournamentError> {
        execute_leaderboard_tournament(
            spec, None, true, config, build, output, None, true, jobs, journal,
        )
    }

    fn assert_same_artifacts(
        expected: &LeaderboardPipelineOutcome,
        actual: &LeaderboardPipelineOutcome,
    ) {
        assert_eq!(actual.results_jsonl, expected.results_jsonl);
        assert_eq!(actual.ratings_json, expected.ratings_json);
        assert_eq!(actual.leaderboard_md, expected.leaderboard_md);
        assert_eq!(actual.results_digest, expected.results_digest);
        assert_eq!(actual.ratings_digest, expected.ratings_digest);
        assert_eq!(actual.config_digest, expected.config_digest);
        assert_eq!(actual.spec_digest, expected.spec_digest);
        assert_eq!(actual.total_matches, expected.total_matches);
        assert_eq!(actual.total_rows, expected.total_rows);
        assert_eq!(actual.eligible_rows, expected.eligible_rows);
        assert_eq!(actual.excluded_rows, expected.excluded_rows);
    }

    fn snapshot(directory: &Path) -> JournalSnapshot {
        fs::read_dir(directory)
            .expect("journal directory")
            .filter_map(|entry| {
                let entry = entry.expect("journal entry");
                let name = entry.file_name().into_string().expect("UTF-8 journal name");
                if name != "manifest.json"
                    && !name.starts_with("primary-")
                    && !name.starts_with("verification-")
                {
                    return None;
                }
                let bytes = fs::read(entry.path()).expect("committed journal bytes");
                let modified = entry
                    .metadata()
                    .expect("committed record metadata")
                    .modified()
                    .expect("committed record modification time");
                Some((name, (bytes, modified)))
            })
            .collect()
    }

    fn copy_selected(records: &JournalSnapshot, directory: &Path, keep: impl Fn(&str) -> bool) {
        fs::create_dir(directory).expect("new recovery fixture directory");
        for (name, (bytes, _)) in records {
            if keep(name) {
                fs::write(directory.join(name), bytes).expect("copy retained record");
            }
        }
    }

    fn assert_retained_records_unchanged(before: &JournalSnapshot, after: &JournalSnapshot) {
        for (name, record) in before {
            assert_eq!(
                after.get(name),
                Some(record),
                "retained bytes and modification time changed for {name}"
            );
        }
    }

    fn assert_refused_before_output(
        result: Result<LeaderboardPipelineOutcome, TournamentError>,
        output: &Path,
    ) -> TournamentError {
        let error = result.expect_err("invalid retained state must stop the tournament");
        assert!(matches!(&error, TournamentError::Resume { .. }), "{error}");
        assert!(
            !output.exists(),
            "refused recovery published final artifacts"
        );
        error
    }

    #[derive(serde::Serialize, serde::Deserialize)]
    struct RecordFixture {
        schema: String,
        journal_digest: String,
        pass: String,
        report: MatchRunReport,
        checksum: String,
    }

    fn rewrite_report(path: &Path, mutate: impl FnOnce(&mut MatchRunReport)) {
        let mut record: RecordFixture =
            serde_json::from_slice(&fs::read(path).expect("original record"))
                .expect("typed completed match");
        mutate(&mut record.report);
        let checksummed = serde_json::to_vec(&(
            &record.schema,
            &record.journal_digest,
            &record.pass,
            &record.report,
        ))
        .expect("canonical checksum input");
        record.checksum = blake3::hash(&checksummed).to_hex().to_string();
        fs::write(path, serde_json::to_vec(&record).expect("canonical record"))
            .expect("write semantically invalid but checksummed fixture");
    }

    #[test]
    fn complete_and_partial_journals_preserve_all_artifacts_across_worker_counts() {
        let directory = tempfile::tempdir().expect("recovery fixtures");
        let spec = specification();
        let config = small_world();
        let build = BuildProvenanceV0::current();
        let clean = execute(&spec, &config, &build, 1, None, None).expect("clean execution");
        assert_eq!(clean.total_matches, 4);
        let journal = directory.path().join("complete");
        fs::create_dir(&journal).expect("journal sharing an existing output directory");
        let notes = journal.join("notes.txt");
        fs::write(&notes, b"Retain these experiment notes.\n").expect("unrelated output file");
        let first = execute(&spec, &config, &build, 2, Some(&journal), Some(&journal))
            .expect("journal every real primary and verification match");
        assert_same_artifacts(&clean, &first);
        for (name, expected) in [
            ("tournament_results.jsonl", clean.results_jsonl.as_bytes()),
            ("ratings.json", clean.ratings_json.as_bytes()),
            ("leaderboard.md", clean.leaderboard_md.as_bytes()),
        ] {
            assert_eq!(
                fs::read(journal.join(name)).expect("published artifact"),
                expected
            );
        }

        let complete = snapshot(&journal);
        assert_eq!(
            complete.len(),
            9,
            "one manifest and two independent sets of four matches"
        );
        let nested_output = journal.join("artifacts");
        let repeated = execute(
            &spec,
            &config,
            &build,
            1,
            Some(&journal),
            Some(&nested_output),
        )
        .expect("already complete journal with a different worker count");
        assert_same_artifacts(&clean, &repeated);
        let after_nested_output = execute(&spec, &config, &build, 3, Some(&journal), None)
            .expect("a nested artifact directory must not become an unplanned match");
        assert_same_artifacts(&clean, &after_nested_output);
        assert_eq!(
            fs::read(&notes).expect("preserved notes"),
            b"Retain these experiment notes.\n"
        );
        assert_eq!(complete, snapshot(&journal));

        let plans = plan(&spec.to_smoke_spec().expect("runtime smoke spec")).expect("match plan");
        let last = plans.last().expect("last planned match").match_id.0;
        let retained_primary = format!("primary-{last:016x}.json");
        let retained_verification = format!("verification-{last:016x}.json");
        for verification_started in [false, true] {
            let partial = directory.path().join(if verification_started {
                "partial-verification"
            } else {
                "partial-primary"
            });
            copy_selected(&complete, &partial, |name| {
                name == "manifest.json"
                    || name == retained_primary
                    || (verification_started
                        && (name.starts_with("primary-") || name == retained_verification))
            });
            // An interrupted writer's bytes are retained but can never stand in for
            // a completed match, even when the pending JSON is truncated.
            let pending = partial.join("pending-00000000000000000000000000000001.json");
            fs::write(&pending, b"{\"report\":").expect("interrupted unpublished bytes");
            let retained = snapshot(&partial);
            let resumed = execute(&spec, &config, &build, 3, Some(&partial), None)
                .expect("recover missing matches from a non-prefix subset");
            assert_same_artifacts(&clean, &resumed);
            let completed = snapshot(&partial);
            assert_retained_records_unchanged(&retained, &completed);
            assert_eq!(completed.len(), complete.len());
            for (name, (bytes, _)) in &complete {
                assert_eq!(&completed.get(name).expect("completed record").0, bytes);
            }
            assert_eq!(
                fs::read(&pending).expect("preserved interrupted bytes"),
                b"{\"report\":"
            );
        }
    }

    #[test]
    fn observed_coverage_survives_resume_and_rejects_incompatible_evidence() {
        let directory = tempfile::tempdir().expect("coverage recovery fixtures");
        let spec = specification();
        let config = ScriptBotsConfig {
            archive_interval: 1,
            archive_min_lifetime_ticks: 1,
            ..super::coverage_world()
        };
        let build = BuildProvenanceV0::current();
        let journal = directory.path().join("observed");
        let first = execute(&spec, &config, &build, 2, Some(&journal), None)
            .expect("completed real behavioral observations");
        let rows = scriptbots_app::tournament::TournamentResultRow::deserialize_jsonl(&first.results_jsonl)
            .expect("published coverage evidence round trip");
        for row in &rows {
            let evidence = row.behavior_coverage.as_ref().expect("one observer per entered arm");
            assert_eq!(evidence.sampled_boundaries, row.ticks_run);
            assert!(evidence.eligible_observations > 0);
            assert_eq!(row.novelty_coverage, evidence.coverage());
        }
        assert!(first.leaderboard_md.contains("Cumulative distinct eligible cells per arm"));
        let before = snapshot(&journal);
        let resumed = execute(&spec, &config, &build, 1, Some(&journal), None)
            .expect("coverage evidence is reused with its completed match");
        assert_same_artifacts(&first, &resumed);
        assert_eq!(before, snapshot(&journal));

        let primary = before.keys().find(|name| name.starts_with("primary-")).unwrap();
        for corruption in [
            "missing-evidence",
            "unsupported-version",
            "wrong-space",
            "wrong-cadence",
            "wrong-total",
            "wrong-score",
            "old-report",
        ] {
            let invalid = directory.path().join(corruption);
            copy_selected(&before, &invalid, |_| true);
            let path = invalid.join(primary);
            if corruption == "old-report" {
                let mut record: serde_json::Value =
                    serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                record["report"].as_object_mut().unwrap().remove("behavior_coverage");
                fs::write(&path, serde_json::to_vec(&record).unwrap()).unwrap();
            } else {
                // Recompute the checksum: refusal must come from semantic evidence
                // validation, not merely byte corruption.
                rewrite_report(&path, |report| {
                    if corruption == "missing-evidence" {
                        report.behavior_coverage.clear();
                        for outcome in report.outcome.per_family.values_mut() {
                            outcome.novelty_coverage = None;
                        }
                        return;
                    }
                    let family = report.plan.spawn_order[0].clone();
                    let evidence = report.behavior_coverage.get_mut(&family).unwrap();
                    match corruption {
                        "unsupported-version" => evidence.schema_version += 1,
                        "wrong-space" => evidence.space.axes[0].domain = (0.0, 2.0),
                        "wrong-cadence" => {
                            evidence.sample_interval_ticks = 2;
                            evidence.sampled_boundaries = report.outcome.ticks_run / 2;
                        }
                        "wrong-total" => evidence.total_cells += 1,
                        "wrong-score" => {
                            report.outcome.per_family.get_mut(family.as_str()).unwrap()
                                .novelty_coverage = Some(0.0);
                        }
                        _ => unreachable!(),
                    }
                });
            }
            let output = directory.path().join(format!("refused-{corruption}"));
            assert_refused_before_output(
                execute(&spec, &config, &build, 2, Some(&invalid), Some(&output)),
                &output,
            );
        }
    }

    #[test]
    fn corrupt_or_misbound_records_are_refused_before_publication() {
        let directory = tempfile::tempdir().expect("corruption fixtures");
        let spec = specification();
        let config = small_world();
        let build = BuildProvenanceV0::current();
        let source = directory.path().join("source");
        execute(&spec, &config, &build, 2, Some(&source), None).expect("valid source journal");
        let complete = snapshot(&source);
        let primary = complete
            .keys()
            .find(|name| name.starts_with("primary-"))
            .expect("primary record");
        let verification = primary.replacen("primary-", "verification-", 1);

        for corruption in [
            "truncated",
            "checksum",
            "wrong-pass",
            "missing-family",
            "missing-manifest",
            "unplanned",
        ] {
            let journal = directory.path().join(corruption);
            copy_selected(&complete, &journal, |name| {
                corruption != "missing-manifest" || name != "manifest.json"
            });
            match corruption {
                "truncated" => {
                    let bytes = &complete[primary].0;
                    fs::write(journal.join(primary), &bytes[..bytes.len() / 2])
                        .expect("truncated committed record");
                }
                "checksum" => {
                    let mut record: RecordFixture = serde_json::from_slice(&complete[primary].0)
                        .expect("valid typed completed match");
                    let first_digit = if record.checksum.starts_with('0') {
                        "1"
                    } else {
                        "0"
                    };
                    record.checksum.replace_range(..1, first_digit);
                    fs::write(
                        journal.join(primary),
                        serde_json::to_vec(&record).expect("canonical record"),
                    )
                    .expect("well-formed record with the wrong checksum");
                }
                "wrong-pass" => {
                    fs::write(journal.join(&verification), &complete[primary].0)
                        .expect("primary record cannot satisfy independent verification");
                }
                "missing-family" => {
                    rewrite_report(&journal.join(primary), |report| {
                        let _ = report.initial_mutation_rates.remove(&BrainKind::new("mlp"));
                    });
                }
                "unplanned" => {
                    fs::write(journal.join("primary-unplanned.json"), &complete[primary].0)
                        .expect("unplanned record");
                }
                "missing-manifest" => {}
                _ => unreachable!(),
            }
            let output = directory.path().join(format!("output-{corruption}"));
            let error = assert_refused_before_output(
                execute(&spec, &config, &build, 2, Some(&journal), Some(&output)),
                &output,
            );
            if corruption == "missing-family" {
                assert!(error.to_string().contains("family matrix"), "{error}");
            }
            if corruption == "checksum" {
                assert!(error.to_string().contains("checksum"), "{error}");
            }
        }
    }

    #[test]
    fn changed_protocol_configuration_and_build_cannot_reuse_completed_matches() {
        let directory = tempfile::tempdir().expect("identity fixtures");
        let spec = specification();
        let config = small_world();
        let build = BuildProvenanceV0::current();
        let source = directory.path().join("source");
        execute(&spec, &config, &build, 1, Some(&source), None).expect("valid source journal");
        let complete = snapshot(&source);
        let mut changed_config = config.clone();
        changed_config.world_width += changed_config.food_cell_size;
        let mut changed_spec = spec.clone();
        changed_spec
            .apply_cli_overrides(None, None, Some(3), None)
            .expect("different tick budget");
        let mut changed_build = build.clone();
        changed_build.lockfile_digest = "different-compiled-dependencies".to_owned();
        for (name, next_spec, next_config, next_build) in [
            ("config", &spec, &changed_config, &build),
            ("protocol", &changed_spec, &config, &build),
            ("build", &spec, &config, &changed_build),
        ] {
            let journal = directory.path().join(name);
            copy_selected(&complete, &journal, |_| true);
            let retained = snapshot(&journal);
            let output = directory.path().join(format!("output-{name}"));
            assert_refused_before_output(
                execute(
                    next_spec,
                    next_config,
                    next_build,
                    2,
                    Some(&journal),
                    Some(&output),
                ),
                &output,
            );
            assert_eq!(retained, snapshot(&journal));
        }
    }

    #[test]
    fn retained_terminal_evidence_is_required_valid_complete_and_at_the_planned_tick() {
        let directory = tempfile::tempdir().expect("terminal evidence fixtures");
        let spec = specification();
        let config = small_world();
        let build = BuildProvenanceV0::current();
        let source = directory.path().join("source");
        execute(&spec, &config, &build, 1, Some(&source), None)
            .expect("real completed matches with terminal science evidence");
        let complete = snapshot(&source);
        let primary = complete
            .keys()
            .find(|name| name.starts_with("primary-"))
            .expect("primary record");
        let original: RecordFixture = serde_json::from_slice(&complete[primary].0)
            .expect("completed match with a typed terminal digest");
        let ticks = original.report.outcome.ticks_run;
        original
            .report
            .final_world_digest
            .validate_contract()
            .unwrap();
        assert_eq!(original.report.final_world_digest.tick.0, ticks);
        assert!(original.report.final_world_digest.evaluator_state_covered);
        assert!(original.report.final_world_digest.factory_state_covered);

        // Produce real, self-consistent evidence that the tournament must still refuse:
        // a different completed tick, and an explicitly opaque legacy factory.
        let wrong_tick =
            scriptbots_app::tournament::run_match(&original.report.plan, ticks + 1, true, &config)
                .expect("actual match completed at a different tick")
                .final_world_digest;
        wrong_tick.validate_contract().unwrap();
        let mut opaque_world = scriptbots_core::WorldState::new(ScriptBotsConfig {
            closed: true,
            population_minimum: 0,
            population_spawn_interval: 0,
            rng_seed: Some(41),
            ..config.clone()
        })
        .expect("world with a real legacy MLP factory");
        opaque_world
            .brain_registry_mut()
            .expect("mutable genesis registry")
            .register("opaque-mlp", |rng| {
                Ok(scriptbots_brain::mlp::MlpBrain::runner(rng))
            });
        for _ in 0..ticks {
            opaque_world.step().expect("empty closed-world tick");
        }
        let opaque = opaque_world
            .world_digest_v1()
            .expect("honest partial coverage");
        opaque.validate_contract().unwrap();
        assert_eq!(opaque.tick.0, ticks);
        assert!(!opaque.factory_state_covered);
        assert_eq!(
            opaque.uncovered_factory_families,
            vec!["opaque-mlp".to_owned()]
        );

        for corruption in ["missing", "inner-hash", "wrong-tick", "uncovered-factory"] {
            let journal = directory.path().join(corruption);
            copy_selected(&complete, &journal, |_| true);
            let path = journal.join(primary);
            match corruption {
                "missing" => {
                    let mut record: serde_json::Value =
                        serde_json::from_slice(&complete[primary].0).expect("record JSON");
                    record["report"]
                        .as_object_mut()
                        .unwrap()
                        .remove("final_world_digest");
                    fs::write(&path, serde_json::to_vec(&record).unwrap())
                        .expect("missing required science evidence");
                }
                "inner-hash" => rewrite_report(&path, |report| {
                    let replacement = if report.final_world_digest.brains.starts_with('0') {
                        "1"
                    } else {
                        "0"
                    };
                    report
                        .final_world_digest
                        .brains
                        .replace_range(..1, replacement);
                    assert!(report.final_world_digest.validate_contract().is_err());
                }),
                "wrong-tick" => rewrite_report(&path, |report| {
                    report.final_world_digest = wrong_tick.clone();
                }),
                "uncovered-factory" => rewrite_report(&path, |report| {
                    report.final_world_digest = opaque.clone();
                }),
                _ => unreachable!(),
            }
            let retained = snapshot(&journal);
            let output = directory.path().join(format!("output-{corruption}"));
            assert_refused_before_output(
                execute(&spec, &config, &build, 2, Some(&journal), Some(&output)),
                &output,
            );
            assert_eq!(
                snapshot(&journal),
                retained,
                "refusal must preserve retained evidence"
            );
        }
    }

    #[test]
    fn independent_pass_refuses_different_terminal_worlds_with_identical_scorecards() {
        let directory = tempfile::tempdir().expect("independent terminal-state comparison");
        let spec = specification();
        let config = small_world();
        let build = BuildProvenanceV0::current();
        let journal = directory.path().join("journal");
        execute(&spec, &config, &build, 2, Some(&journal), None)
            .expect("two actual independent executions");
        let complete = snapshot(&journal);
        let mut primaries = complete.keys().filter(|name| name.starts_with("primary-"));
        let primary = primaries.next().expect("first primary match");
        let other = primaries.next().expect("another independent match");
        let original: RecordFixture = serde_json::from_slice(&complete[primary].0).unwrap();
        let alternative: RecordFixture = serde_json::from_slice(&complete[other].0).unwrap();
        let verification = primary.replacen("primary-", "verification-", 1);
        let before: RecordFixture = serde_json::from_slice(&complete[&verification].0).unwrap();
        assert_eq!(
            before.report.final_world_digest,
            original.report.final_world_digest
        );
        assert_ne!(
            before.report.final_world_digest,
            alternative.report.final_world_digest
        );
        assert_eq!(
            before.report.final_world_digest.tick,
            alternative.report.final_world_digest.tick
        );
        alternative
            .report
            .final_world_digest
            .validate_contract()
            .unwrap();

        // Keep every score, founder observation and input identity unchanged. Supply a
        // different valid terminal world and a fresh outer checksum, so neither row
        // equality without this field nor a malformed-record check can catch the fault.
        rewrite_report(&journal.join(&verification), |report| {
            report.final_world_digest = alternative.report.final_world_digest;
        });
        let altered: RecordFixture =
            serde_json::from_slice(&fs::read(journal.join(&verification)).unwrap()).unwrap();
        assert_eq!(altered.report.outcome, before.report.outcome);
        assert_eq!(altered.report.plan, before.report.plan);
        assert_eq!(altered.report.config_digest, before.report.config_digest);
        assert_eq!(
            altered.report.initial_genome_digests,
            before.report.initial_genome_digests
        );
        assert_eq!(altered.report.agents_final, before.report.agents_final);
        let retained = snapshot(&journal);
        let output = directory.path().join("refused-publication");
        let error = execute(&spec, &config, &build, 1, Some(&journal), Some(&output))
            .expect_err("equal aggregate scores must not hide a divergent terminal world");
        assert!(
            matches!(
                &error,
                TournamentError::TerminalReproducibility { match_id, differing_lanes, primary_digest, verification_digest }
                    if *match_id == original.report.plan.match_id.0
                        && !differing_lanes.is_empty()
                        && primary_digest == &original.report.final_world_digest.overall
                        && verification_digest == &altered.report.final_world_digest.overall
            ),
            "{error}"
        );
        assert!(
            !output.exists(),
            "divergent independent pass published artifacts"
        );
        assert_eq!(snapshot(&journal), retained);
    }

    #[test]
    fn historical_rows_remain_readable_but_cannot_supply_terminal_science_evidence() {
        use scriptbots_app::tournament::leaderboard::{
            TournamentResultRow, validate_result_matrix,
        };

        let spec = specification();
        let build = BuildProvenanceV0::current();
        let outcome = execute(&spec, &small_world(), &build, 1, None, None)
            .expect("current tournament publication");
        let rows = TournamentResultRow::deserialize_jsonl(&outcome.results_jsonl).unwrap();
        assert!(rows.iter().all(|row| row.final_world_digest.is_some()));
        let runtime = spec.to_smoke_spec().unwrap();
        let protocol = &rows[0].protocol_digest;
        validate_result_matrix(&rows, &runtime, protocol, &build)
            .expect("current complete terminal evidence");

        let mut historical_rows = rows.clone();
        for row in &mut historical_rows {
            row.final_world_digest = None;
            // Match the historical manifest contract: hash the canonical row with
            // an empty manifest field, without inventing missing terminal evidence.
            row.manifest_digest.clear();
            row.manifest_digest = blake3::hash(&serde_json::to_vec(row).unwrap())
                .to_hex()
                .to_string();
        }
        let historical = TournamentResultRow::serialize_jsonl(&historical_rows).unwrap();
        assert!(!historical.contains("final_world_digest"));
        let decoded = TournamentResultRow::deserialize_jsonl(&historical)
            .expect("historical aggregate-only rows remain inspectable");
        assert!(decoded.iter().all(|row| row.final_world_digest.is_none()));
        assert!(
            !TournamentResultRow::serialize_jsonl(&decoded)
                .unwrap()
                .contains("final_world_digest")
        );
        let error = validate_result_matrix(&decoded, &runtime, protocol, &build)
            .expect_err("historical scorecards cannot be promoted to terminal-state verification");
        assert!(error.to_string().contains("terminal"), "{error}");
    }

    #[test]
    fn open_world_recovery_keeps_unattributed_newcomers_in_population_denominators() {
        let directory = tempfile::tempdir().expect("open-world recovery fixtures");
        let mut spec = specification();
        spec.apply_cli_overrides(Some("mlp-a,mlp-b"), None, None, None)
            .expect("distinct arms sharing one registered brain family");
        spec.tournament.closed = false;
        spec.smoke.as_mut().expect("smoke settings").closed = false;
        let config = ScriptBotsConfig {
            population_minimum: 0,
            population_spawn_interval: 1,
            population_spawn_count: 2,
            population_crossover_chance: 0.0,
            reproduction_energy_threshold: 0.0,
            reproduction_partner_chance: 0.0,
            ..small_world()
        };
        let build = BuildProvenanceV0::current();
        let runtime = spec.to_smoke_spec().expect("open-world runtime spec");
        let reports = PreparedTournament::new(&runtime, &config)
            .expect("admit open-world arms")
            .run(1)
            .expect("real injected newcomers");
        for report in &reports {
            let attributed = report.agents_final.values().sum::<usize>();
            assert!(
                attributed > 0 && attributed < report.total_agents_final,
                "the fixture needs live founders and unattributed newcomers"
            );
            for family in &report.plan.spawn_order {
                let live = report.agents_final.get(family).copied().unwrap_or(0);
                let expected = live as f64 / report.total_agents_final as f64;
                assert_eq!(
                    report.outcome.per_family[family.as_str()]
                        .survival_share
                        .to_bits(),
                    expected.to_bits()
                );
            }
        }
        let clean = execute(&spec, &config, &build, 1, None, None).expect("open-world baseline");
        let journal = directory.path().join("complete");
        let first = execute(&spec, &config, &build, 2, Some(&journal), None)
            .expect("open-world journal accepts its actual survival denominators");
        assert_same_artifacts(&clean, &first);
        let resumed = execute(&spec, &config, &build, 1, Some(&journal), None)
            .expect("open-world completed matches resume");
        assert_same_artifacts(&clean, &resumed);

        let complete = snapshot(&journal);
        let corrupted = directory.path().join("impossible-population");
        copy_selected(&complete, &corrupted, |_| true);
        let primary = complete
            .keys()
            .find(|name| name.starts_with("primary-"))
            .expect("primary record");
        rewrite_report(&corrupted.join(primary), |report| {
            report.total_agents_final = report
                .agents_final
                .values()
                .sum::<usize>()
                .checked_sub(1)
                .expect("attributed founders remain alive");
        });
        let output = directory.path().join("refused-artifacts");
        let error = assert_refused_before_output(
            execute(&spec, &config, &build, 2, Some(&corrupted), Some(&output)),
            &output,
        );
        assert!(error.to_string().contains("population"), "{error}");
    }
}

#[test]
fn matches_reproduce_byte_identical_outcomes() {
    let spec = two_family_spec(150);
    let plans = plan(&spec).expect("balanced plan");
    assert_eq!(plans.len(), 2, "[A,B] and [B,A]");
    for match_plan in &plans {
        let first =
            run_match(match_plan, spec.ticks, spec.closed, &small_world()).expect("first run");
        let second =
            run_match(match_plan, spec.ticks, spec.closed, &small_world()).expect("second run");
        assert_eq!(
            first.outcome, second.outcome,
            "a match must reproduce its outcome byte-identically"
        );
        assert_eq!(
            first.config_digest, second.config_digest,
            "the config digest must be stable across invocations"
        );
        assert_eq!(first.final_world_digest, second.final_world_digest);
        first.final_world_digest.validate_contract().unwrap();
        assert_eq!(first.final_world_digest.tick.0, spec.ticks);
        assert!(first.final_world_digest.evaluator_state_covered);
        assert!(first.final_world_digest.factory_state_covered);
    }
}

#[test]
fn seed_allocation_is_deterministic_across_order_assignments() {
    let spec = two_family_spec(50);
    let plans = plan(&spec).expect("balanced plan");
    let replayed = plan(&spec).expect("replayed balanced plan");
    assert_eq!(plans.len(), 2);
    assert_eq!(plans, replayed, "seed allocation is pure and repeatable");
    // The two assignments share the root seed; their hash-allocated seeds must differ by
    // match index but recompute identically every time.
    assert_ne!(plans[0].world_seed, plans[1].world_seed);
    assert_ne!(plans[0].brain_seed, plans[1].brain_seed);
    assert_eq!(plans[0].cohort, plans[1].cohort, "equal cohorts everywhere");
}

#[test]
fn open_world_stamps_the_respawn_warning_into_every_outcome() {
    let mut spec = two_family_spec(60);
    spec.closed = false;
    let plans = plan(&spec).expect("plan");
    let report =
        run_match(&plans[0], spec.ticks, spec.closed, &small_world()).expect("open-world match");
    assert!(
        report
            .outcome
            .warnings
            .iter()
            .any(|warning| warning.contains("open-world respawn active")),
        "an open world must stamp the respawn qualifier: {:?}",
        report.outcome.warnings
    );
}

#[test]
fn null_tournament_arms_are_indistinguishable_beyond_seed_noise() {
    // The same adapter entered under two names: any systematic gap between the arms is
    // harness bias (order, cohort, seed correlation), not a brain difference. This is the
    // test that catches an off-by-one the leaderboard would happily publish.
    let spec = TournamentSpec {
        families: vec![MLP_A, MLP_B],
        seeds: vec![7, 11, 13, 17],
        ticks: 200,
        cohort_size: 16,
        order_policy: OrderPolicy::BothAssignments,
        closed: true,
        config_layers: Vec::new(),
    };
    let plans = plan(&spec).expect("null plan");
    assert_eq!(plans.len(), 8, "4 seeds x 2 assignments");

    let mut gap_max = 0.0_f64;
    let mut total_a = 0.0_f64;
    let mut total_b = 0.0_f64;
    for match_plan in &plans {
        let report =
            run_match(match_plan, spec.ticks, spec.closed, &small_world()).expect("null match");
        let share_of = |family: BrainKind| -> f64 {
            report
                .outcome
                .per_family
                .get(family.as_str())
                .unwrap_or_else(|| panic!("missing outcome row for {}", family.as_str()))
                .survival_share
        };
        let gap = (share_of(MLP_A) - share_of(MLP_B)).abs();
        gap_max = gap_max.max(gap);
        total_a += share_of(MLP_A);
        total_b += share_of(MLP_B);
    }
    let mean_gap = (total_a - total_b).abs() / plans.len() as f64;
    assert!(
        mean_gap <= 0.10,
        "null tournament: mean survival-share gap {mean_gap:.4} exceeds the seed-noise band"
    );
    eprintln!(
        "null tournament evidence: mean gap {mean_gap:.4}, max per-match gap {gap_max:.4} over {} matches",
        plans.len()
    );
}

#[test]
fn run_tournament_reproduces_identical_report_sets() {
    let spec = two_family_spec(120);
    let first = run_tournament(&spec, &small_world()).expect("tournament one");
    let second =
        run_tournament_with_jobs(&spec, &small_world(), 8).expect("parallel tournament two");
    assert_eq!(first.len(), 2, "two assignments");
    assert_eq!(first.len(), second.len());
    for (a, b) in first.iter().zip(second.iter()) {
        assert_eq!(a.outcome, b.outcome, "report sets are byte-identical");
        assert_eq!(a.config_digest, b.config_digest);
        assert_eq!(
            a.final_world_digest, b.final_world_digest,
            "parallel execution changed terminal science"
        );
    }
    assert!(
        first
            .iter()
            .all(|report| report.config_digest == first[0].config_digest),
        "every arm ran the same effective config"
    );
}

#[test]
fn prepared_tournament_freezes_layer_contents_and_real_match_outcomes() {
    let directory = tempfile::tempdir().expect("configuration directory");
    let layer = directory.path().join("ecology.toml");
    std::fs::write(&layer, "reproduction_energy_threshold = 0.0\n")
        .expect("initial reproduction-disabled layer");
    let mut spec = two_family_spec(1);
    spec.seeds = vec![42, 137];
    spec.config_layers.push(layer.clone());
    let base = ScriptBotsConfig {
        reproduction_cooldown: 1,
        reproduction_attempt_interval: 0,
        reproduction_attempt_chance: 1.0,
        reproduction_energy_cost: 0.0,
        reproduction_partner_chance: 0.0,
        ..small_world()
    };
    let prepared = PreparedTournament::new(&spec, &base).expect("freeze original inputs");
    assert_eq!(
        prepared.config().reproduction_energy_threshold.to_bits(),
        0.0_f32.to_bits()
    );
    let serial = prepared.run(1).expect("original independent worlds");
    assert_eq!(serial.len(), 4, "two seeds by two order assignments");
    assert!(serial.iter().all(|report| {
        report
            .outcome
            .per_family
            .values()
            .all(|family| family.max_lineage_depth == 0)
    }));

    // A real file edit must affect only a new admission, not the second
    // independent execution of an already prepared scientific protocol.
    std::fs::write(&layer, "reproduction_energy_threshold = 0.1\n")
        .expect("replace layer with reproduction-enabled ecology");
    let parallel = prepared.run(2).expect("frozen inputs with two workers");
    assert_eq!(serial.len(), parallel.len());
    for ((first, repeated), expected_plan) in serial
        .iter()
        .zip(&parallel)
        .zip(plan(&spec).expect("original match order"))
    {
        assert_eq!(first.plan, expected_plan);
        assert_eq!(first.plan, repeated.plan);
        assert_eq!(first.outcome, repeated.outcome);
        assert_eq!(first.config_digest, repeated.config_digest);
        assert_eq!(first.agents_final, repeated.agents_final);
        assert_eq!(first.total_agents_final, repeated.total_agents_final);
        assert_eq!(
            first.initial_brain_source_scalars,
            repeated.initial_brain_source_scalars
        );
        assert_eq!(
            first.initial_genome_digests,
            repeated.initial_genome_digests
        );
        assert_eq!(
            first.initial_mutation_rates,
            repeated.initial_mutation_rates
        );
    }

    let fresh = PreparedTournament::new(&spec, &base).expect("admit changed ecology");
    assert_eq!(
        fresh.config().reproduction_energy_threshold.to_bits(),
        0.1_f32.to_bits()
    );
    let changed = fresh.run(2).expect("new worlds consume the changed layer");
    assert_eq!(changed.len(), serial.len());
    for (original, changed) in serial.iter().zip(&changed) {
        assert_eq!(original.plan, changed.plan);
        assert_ne!(original.config_digest, changed.config_digest);
        assert!(
            changed
                .outcome
                .per_family
                .values()
                .any(|family| family.max_lineage_depth > 0),
            "the changed layer must cause actual offspring, not merely a new label"
        );
    }
}

#[test]
fn prepared_tournament_refuses_malformed_inputs_before_execution() {
    let base = small_world();
    let mut spec = two_family_spec(1);
    spec.families[1] = MLP_A;
    assert!(matches!(
        PreparedTournament::new(&spec, &base),
        Err(TournamentError::DuplicateFamilies { .. })
    ));

    let directory = tempfile::tempdir().expect("configuration directory");
    let layer = directory.path().join("invalid.toml");
    let mut spec = two_family_spec(1);
    spec.config_layers.push(layer.clone());
    assert!(matches!(
        PreparedTournament::new(&spec, &base),
        Err(TournamentError::ConfigLayer { .. })
    ));
    std::fs::write(&layer, "world_width = [").expect("malformed TOML");
    assert!(matches!(
        PreparedTournament::new(&spec, &base),
        Err(TournamentError::ConfigLayer { .. })
    ));
    std::fs::write(&layer, "world_width = 0\n").expect("invalid world configuration");
    let error = PreparedTournament::new(&spec, &base)
        .expect_err("reject an invalid effective configuration at preparation");
    assert!(matches!(
        error,
        TournamentError::UnbalancedOrders { ref reason }
            if reason.contains("invalid tournament configuration")
    ));
}

#[test]
fn prepared_tournament_refuses_unavailable_families_before_execution() {
    let base = small_world();
    let mut spec = two_family_spec(1);
    spec.families[1] = BrainKind::new("missing-adapter");
    let error = PreparedTournament::new(&spec, &base)
        .expect_err("an unknown family cannot enter an admitted tournament");
    assert!(matches!(
        error,
        TournamentError::UnbalancedOrders { ref reason }
            if reason.contains("missing-adapter") && reason.contains("no built-in adapter")
    ));

    #[cfg(not(feature = "brain-ft"))]
    {
        spec.families[1] = BrainKind::new("ft");
        let error = PreparedTournament::new(&spec, &base)
            .expect_err("Ft needs its compiled feature before admission");
        assert!(matches!(
            error,
            TournamentError::UnavailableBrainFamily { ref family, ref reason }
                if family == "ft" && reason.contains("brain-ft")
        ));
    }
    #[cfg(not(feature = "neuro"))]
    {
        spec.families[1] = BrainKind::new("neuro");
        let error = PreparedTournament::new(&spec, &base)
            .expect_err("NeuroFlow needs its compiled feature before admission");
        assert!(matches!(
            error,
            TournamentError::UnavailableBrainFamily { ref family, ref reason }
                if family == "neuro" && reason.contains("neuro feature")
        ));
    }
}

#[test]
fn config_drift_guard_rejects_mismatched_arms() {
    // The guard compares digests across arms; a fault-injected mutation anywhere must
    // surface as ConfigDrift, not as a publishable finding.
    let spec = two_family_spec(10);
    let mut reports = run_tournament(&spec, &small_world()).expect("clean tournament");
    reports[1].config_digest = "tampered".to_owned();
    let error =
        enforce_no_config_drift(&reports).expect_err("a tampered arm must fail the drift guard");
    assert!(
        matches!(error, TournamentError::ConfigDrift { .. }),
        "expected ConfigDrift, got {error}"
    );
    assert!(
        error.to_string().contains("tampered"),
        "the drift error names the divergent digest: {error}"
    );
}

#[test]
fn outcomes_record_every_family_with_warnings_channel() {
    let spec = two_family_spec(40);
    let plans = plan(&spec).expect("plan");
    let report = run_match(&plans[0], spec.ticks, spec.closed, &small_world()).expect("match");
    let outcome: &MatchOutcome = &report.outcome;
    assert_eq!(
        outcome.per_family.len(),
        2,
        "every entered family has an outcome row"
    );
    assert!(
        outcome
            .per_family
            .values()
            .all(|outcome| outcome.survival_share >= 0.0 && outcome.survival_share <= 1.0),
        "survival shares are probabilities"
    );
}

#[test]
fn named_family_rows_preserve_the_exact_entered_arm_evidence() {
    use scriptbots_app::{
        BuildProvenanceV0,
        tournament::{
            leaderboard::{rows_to_match_outcomes, validate_result_matrix},
            reports_to_result_rows,
        },
    };

    let spec = two_family_spec(4);
    let reports = run_tournament(&spec, &small_world()).expect("real matches");
    let build = BuildProvenanceV0::current();
    let rows = reports_to_result_rows(
        &reports,
        "cpu_simd",
        "exact",
        true,
        "named-arm-test",
        &build,
    );
    assert_eq!(rows.len(), 4);
    validate_result_matrix(&rows, &spec, "named-arm-test", &build).expect("exact arm matrix");
    for reconstructed in rows_to_match_outcomes(&rows) {
        let original = reports
            .iter()
            .find(|report| report.outcome.match_id == reconstructed.match_id)
            .expect("original match");
        assert_eq!(reconstructed, original.outcome);
    }
    for row in rows {
        let report = reports
            .iter()
            .find(|report| report.outcome.match_id.0 == row.match_id)
            .expect("matching run");
        let entered = BrainKind::from(row.family);
        assert_eq!(
            row.initial_genome_digest,
            report.initial_genome_digests[&entered]
        );
        assert_eq!(
            row.initial_brain_source_scalars,
            report.initial_brain_source_scalars[&entered]
        );
        assert_eq!(
            row.initial_mutation_rates,
            report.initial_mutation_rates[&entered]
        );
        assert_eq!(
            row.agents_final,
            report.agents_final.get(&entered).copied().unwrap_or(0)
        );
    }
}

#[cfg(not(feature = "neuro"))]
#[test]
fn neuroflow_tournament_requires_the_feature_without_substitution() {
    for name in [
        "neuro",
        "neuroflow",
        "ml.neuroflow",
        "neuro-control",
        "neuro.baseline",
        "neuroflow-control",
        "neuroflow.baseline",
        "ml.neuroflow-control",
        "ml.neuroflow.baseline",
    ] {
        let mut spec = two_family_spec(1);
        spec.families[1] = BrainKind::from(name.to_owned());
        let error = run_tournament_with_jobs(&spec, &small_world(), 2)
            .expect_err("NeuroFlow without its compiled feature");
        assert!(matches!(
            error,
            TournamentError::UnavailableBrainFamily { ref family, ref reason }
                if family == name && reason.contains("neuro feature")
        ));
    }
}

#[test]
fn neuroflow_spec_aliases_share_identity_and_named_arms_remain_distinct() {
    use scriptbots_app::tournament::{TournamentSpecFile, to_brain_kind};

    for alias in ["neuro", "neuroflow", "ml.neuroflow"] {
        assert_eq!(to_brain_kind(alias), BrainKind::new("neuro"));
    }
    for named in [
        "neuro-control",
        "neuroflow.treatment",
        "ml.neuroflow-control",
    ] {
        assert_eq!(to_brain_kind(named).as_str(), named);
        assert_ne!(to_brain_kind(named), to_brain_kind("neuro"));
    }

    let mut spec = TournamentSpecFile::from_toml_str(include_str!("../../../tournament/spec.toml"))
        .expect("existing spec");
    for aliases in ["neuro,neuroflow", "neuro,ml.neuroflow"] {
        spec.apply_cli_overrides(Some(aliases), Some("1"), Some(1), Some(8))
            .expect("explicit alias entries");
        assert!(matches!(
            plan(&spec.to_spec().unwrap()),
            Err(TournamentError::DuplicateFamilies { family }) if family == "neuro"
        ));
    }
    spec.apply_cli_overrides(
        Some("neuro-control,neuroflow.treatment"),
        Some("1"),
        Some(1),
        Some(8),
    )
    .expect("two distinct named arms");
    let named = spec.to_spec().unwrap();
    assert_eq!(
        named.families,
        vec![
            BrainKind::new("neuro-control"),
            BrainKind::new("neuroflow.treatment")
        ]
    );
    let assignments = plan(&named).expect("named same-family controls remain legal");
    assert_eq!(assignments.len(), 2);
    assert!(assignments.iter().all(|entry| {
        entry.cohort[&BrainKind::new("neuro-control")] == 4
            && entry.cohort[&BrainKind::new("neuroflow.treatment")] == 4
    }));
}

#[cfg(feature = "neuro")]
fn configured_neuro_world() -> ScriptBotsConfig {
    let mut config = small_world();
    // This switch controls the Mixed preset, not an explicitly entered tournament family.
    config.neuroflow.enabled = false;
    config.neuroflow.hidden_layers = vec![7, 3];
    config.neuroflow.activation = scriptbots_core::NeuroflowActivationKind::Sigmoid;
    config
}

#[cfg(feature = "neuro")]
const CONFIGURED_NEURO_SOURCE_SCALARS: usize = (scriptbots_core::INPUT_SIZE + 1) * 7
    + (7 + 1) * 3
    + (3 + 1) * scriptbots_core::OUTPUT_SIZE
    + 4 * (7 + 3 + scriptbots_core::OUTPUT_SIZE)
    + 3;

#[cfg(feature = "neuro")]
#[test]
fn configured_neuroflow_matches_preserve_exact_parallel_genomes_and_arm_evidence() {
    let neuro = BrainKind::new("neuroflow.treatment");
    let mut spec = two_family_spec(8);
    spec.families[1] = neuro.clone();
    spec.cohort_size = 8;
    spec.seeds = vec![17, 29];
    let config = configured_neuro_world();
    let serial = run_tournament(&spec, &config).expect("configured NeuroFlow matches");
    let parallel =
        run_tournament_with_jobs(&spec, &config, 2).expect("parallel configured NeuroFlow matches");
    assert_eq!(serial.len(), 4);
    assert_eq!(parallel.len(), serial.len());
    for (first, repeated) in serial.iter().zip(&parallel) {
        assert_eq!(first.outcome, repeated.outcome);
        assert_eq!(first.config_digest, repeated.config_digest);
        assert_eq!(first.agents_final, repeated.agents_final);
        assert_eq!(
            first.initial_genome_digests,
            repeated.initial_genome_digests
        );
        assert_eq!(
            first.initial_mutation_rates,
            repeated.initial_mutation_rates
        );
        assert_eq!(
            first.initial_brain_source_scalars,
            repeated.initial_brain_source_scalars
        );
        assert_eq!(first.outcome.ticks_run, spec.ticks);
        assert!(first.outcome.family(neuro.clone()).is_some());
        assert_eq!(
            first.initial_brain_source_scalars[&neuro],
            CONFIGURED_NEURO_SOURCE_SCALARS
        );
        assert_eq!(first.initial_genome_digests[&neuro].len(), 64);
        assert_ne!(
            first.initial_genome_digests[&neuro],
            first.initial_genome_digests[&MLP_A]
        );
        assert_eq!(first.initial_mutation_rates[&neuro].len(), 4);
        assert!(first.outcome.warnings.iter().any(|warning| {
            warning.contains("validated NeuroFlow genome topology")
                && warning.contains("not recorded tick-zero activity")
        }));
    }

    let rows = scriptbots_app::tournament::reports_to_result_rows(
        &serial,
        "cpu_simd",
        "exact",
        true,
        "configured-neuro-named-arm",
        &scriptbots_app::BuildProvenanceV0::current(),
    );
    let neuro_rows: Vec<_> = rows
        .iter()
        .filter(|row| row.family == neuro.as_str())
        .collect();
    assert_eq!(neuro_rows.len(), 4);
    assert!(neuro_rows.iter().all(|row| {
        row.initial_brain_source_scalars == CONFIGURED_NEURO_SOURCE_SCALARS
            && row.initial_genome_digest.len() == 64
            && row.initial_mutation_rates.len() == 4
    }));
}

#[cfg(feature = "neuro")]
#[test]
fn neuroflow_constructor_changes_bind_genomes_and_preserve_the_other_family_seed() {
    let neuro = BrainKind::new("ml.neuroflow");
    let mut spec = two_family_spec(4);
    spec.families[1] = neuro.clone();
    spec.cohort_size = 8;
    let match_plan = &plan(&spec).unwrap()[0];
    let config = configured_neuro_world();
    let baseline = run_match(match_plan, spec.ticks, spec.closed, &config).unwrap();
    let mut architecture = config.clone();
    architecture.neuroflow.hidden_layers = vec![11, 5];
    let mut activation = config.clone();
    activation.neuroflow.activation = scriptbots_core::NeuroflowActivationKind::Relu;
    let larger_source_scalars = (scriptbots_core::INPUT_SIZE + 1) * 11
        + (11 + 1) * 5
        + (5 + 1) * scriptbots_core::OUTPUT_SIZE
        + 4 * (11 + 5 + scriptbots_core::OUTPUT_SIZE)
        + 3;
    for (changed, expected_scalars) in [
        (architecture, larger_source_scalars),
        (activation, CONFIGURED_NEURO_SOURCE_SCALARS),
    ] {
        let report = run_match(match_plan, spec.ticks, spec.closed, &changed)
            .expect("changed configured NeuroFlow constructor");
        assert_ne!(report.config_digest, baseline.config_digest);
        assert_ne!(
            report.initial_genome_digests[&neuro],
            baseline.initial_genome_digests[&neuro]
        );
        assert_eq!(
            report.initial_genome_digests[&MLP_A], baseline.initial_genome_digests[&MLP_A],
            "changing NeuroFlow settings must not displace the other family's brain seed"
        );
        assert_eq!(
            report.initial_mutation_rates,
            baseline.initial_mutation_rates
        );
        assert_eq!(
            report.initial_brain_source_scalars[&neuro],
            expected_scalars
        );
    }
}

#[cfg(feature = "neuro")]
#[test]
fn neuroflow_tournament_refuses_genome_and_state_budgets_before_matches() {
    let mut spec = two_family_spec(1);
    spec.families[1] = BrainKind::new("neuro");
    spec.cohort_size = 8;
    for (layers, field) in [
        (vec![256, 256, 256], "genome_payload_bytes"),
        ([1000, 1].repeat(9), "evaluator_state_payload_bytes"),
    ] {
        let mut config = configured_neuro_world();
        config.neuroflow.hidden_layers = layers;
        config
            .validate()
            .expect("architecture remains within core config bounds");
        let error = run_tournament_with_jobs(&spec, &config, 2)
            .expect_err("configured versioned payload exceeds its declared budget");
        assert!(matches!(
            error,
            TournamentError::UnbalancedOrders { ref reason }
                if reason.contains("NeuroFlow adapter construction") && reason.contains(field)
        ));
    }
}

#[cfg(feature = "neuro")]
#[test]
fn neuroflow_leaderboard_retains_configured_topology_and_equal_parameter_refusals() {
    use scriptbots_app::{
        BuildProvenanceV0,
        tournament::{TournamentResultRow, TournamentSpecFile, execute_leaderboard_tournament},
    };

    let mut spec = TournamentSpecFile::from_toml_str(include_str!("../../../tournament/spec.toml"))
        .expect("existing constrained spec");
    spec.apply_cli_overrides(Some("mlp,neuroflow"), Some("17,29"), Some(4), Some(8))
        .expect("explicit NeuroFlow CLI entry");
    let config = configured_neuro_world();
    let build = BuildProvenanceV0::current();
    let constrained = execute_leaderboard_tournament(
        &spec, None, true, &config, &build, None, None, true, 1, None,
    )
    .expect_err("the 200-cell profile cannot certify the configured NeuroFlow architecture");
    assert!(matches!(
        constrained,
        TournamentError::Publication { reason }
            if reason.contains("observed initial family topology differs")
    ));

    // Explicitly compare different architectures without retaining an equal-cell-count claim.
    spec.parameters = None;
    spec.tournament.title = "Configured NeuroFlow architecture comparison".to_owned();
    let outcome = execute_leaderboard_tournament(
        &spec, None, true, &config, &build, None, None, true, 2, None,
    )
    .expect("configured NeuroFlow leaderboard with an independent identical rerun");
    assert_eq!(outcome.total_matches, 4);
    assert_eq!(outcome.eligible_rows, 8);
    assert_eq!(outcome.excluded_rows, 0);
    let rows = TournamentResultRow::deserialize_jsonl(&outcome.results_jsonl).unwrap();
    let neuro_rows: Vec<_> = rows.iter().filter(|row| row.family == "neuro").collect();
    assert_eq!(neuro_rows.len(), 4);
    assert!(neuro_rows.iter().all(|row| {
        row.ticks_run == 4
            && row.initial_genome_digest.len() == 64
            && row.initial_brain_source_scalars == CONFIGURED_NEURO_SOURCE_SCALARS
            && row.initial_mutation_rates.len() == 4
            && row.warnings.iter().any(|warning| {
                warning.contains("validated NeuroFlow genome topology")
                    && warning.contains("not recorded tick-zero activity")
            })
    }));
    assert!(
        outcome
            .leaderboard_md
            .contains("NeuroFlow counts validated genome")
    );
    assert!(
        outcome
            .leaderboard_md
            .contains("without claiming tick-zero activity")
    );
    assert!(outcome.leaderboard_md.contains("neuro-survival_share"));
}

#[cfg(not(feature = "brain-ft"))]
#[test]
fn ft_tournament_requires_the_feature_without_substitution() {
    for name in ["ft", "frankentorch", "ft-control", "ft.baseline"] {
        let mut spec = two_family_spec(1);
        spec.families[1] = BrainKind::from(name.to_owned());
        let error = run_tournament_with_jobs(&spec, &small_world(), 2)
            .expect_err("Ft without its compiled feature");
        assert!(matches!(
            error,
            TournamentError::UnavailableBrainFamily { ref family, ref reason }
                if family == name && reason.contains("brain-ft")
        ));
    }
}

#[test]
fn ft_spec_aliases_have_one_identity_and_keep_explicit_control_arms() {
    use scriptbots_app::tournament::{TournamentSpecFile, to_brain_kind};

    assert_eq!(to_brain_kind("frankentorch"), to_brain_kind("ft"));
    assert_ne!(to_brain_kind("ft-control"), to_brain_kind("ft"));
    let mut spec = TournamentSpecFile::from_toml_str(include_str!("../../../tournament/spec.toml"))
        .expect("existing spec");
    spec.apply_cli_overrides(Some("ft,frankentorch"), Some("1"), Some(1), Some(8))
        .expect("CLI overrides");
    assert!(matches!(
        plan(&spec.to_spec().unwrap()),
        Err(TournamentError::DuplicateFamilies { family }) if family == "ft"
    ));
}

#[test]
fn ft_comparison_preset_admits_bounded_mixed_architectures_explicitly() {
    use scriptbots_app::tournament::TournamentSpecFile;

    let spec_file =
        TournamentSpecFile::from_toml_str(include_str!("../../../tournament/ft_comparison.toml"))
            .expect("shipped Ft comparison preset");
    assert!(spec_file.parameters.is_none());
    assert!(
        spec_file
            .tournament
            .title
            .contains("architecture comparison")
    );
    assert!(
        spec_file
            .reproducibility
            .as_ref()
            .expect("explicit repeatability policy")
            .require_identical_rerun
    );
    for spec in [
        spec_file.to_spec().unwrap(),
        spec_file.to_smoke_spec().unwrap(),
    ] {
        assert_eq!(
            spec.families,
            vec![BrainKind::new("mlp"), BrainKind::new("ft")]
        );
        assert!(spec.closed);
        assert_eq!(spec.order_policy, OrderPolicy::BothAssignments);
        let plans = plan(&spec).expect("balanced bounded comparison");
        assert_eq!(plans.len(), spec.seeds.len() * 2);
        let repeated_tick_budget = plans.len() as u64 * spec.ticks * 2;
        assert!(repeated_tick_budget <= 4_096);
        assert!(plans.iter().all(|entry| {
            entry.cohort[&BrainKind::new("ft")] == entry.cohort[&BrainKind::new("mlp")]
        }));
    }
}

#[cfg(feature = "brain-ft")]
#[test]
fn ft_tournament_runs_real_genomes_with_repeatable_parallel_outcomes() {
    let mut spec = two_family_spec(16);
    spec.families[1] = BrainKind::new("frankentorch");
    spec.cohort_size = 8;
    spec.seeds = vec![17, 29];
    let serial = run_tournament(&spec, &small_world()).expect("Ft matches");
    let parallel = run_tournament_with_jobs(&spec, &small_world(), 2).expect("parallel Ft matches");
    assert_eq!(serial.len(), 4);
    for (first, repeated) in serial.iter().zip(parallel) {
        assert_eq!(first.outcome, repeated.outcome);
        assert_eq!(first.config_digest, repeated.config_digest);
        assert_eq!(
            first.initial_genome_digests,
            repeated.initial_genome_digests
        );
        assert_eq!(
            first.initial_mutation_rates,
            repeated.initial_mutation_rates
        );
        let ft = BrainKind::new("frankentorch");
        assert_eq!(first.outcome.ticks_run, spec.ticks);
        assert!(first.outcome.family(ft.clone()).is_some());
        assert!(first.initial_brain_source_scalars[&ft] > 0);
        assert_ne!(
            first.initial_genome_digests[&ft],
            first.initial_genome_digests[&MLP_A]
        );
        assert!(first.outcome.warnings.iter().any(|warning| {
            warning.contains("validated genome topology")
                && warning.contains("not recorded tick-zero activity")
        }));
    }

    let rows = scriptbots_app::tournament::reports_to_result_rows(
        &serial,
        "cpu_simd",
        "exact",
        true,
        "ft-alias-test",
        &scriptbots_app::BuildProvenanceV0::current(),
    );
    assert_eq!(
        rows.iter()
            .filter(|row| row.family == "frankentorch")
            .count(),
        4
    );
    assert!(rows.iter().all(|row| row.initial_genome_digest.len() == 64));
}

#[cfg(feature = "brain-ft")]
#[test]
fn ft_leaderboard_carries_topology_provenance_and_keeps_profile_constraints() {
    use scriptbots_app::{
        BuildProvenanceV0,
        tournament::{TournamentResultRow, TournamentSpecFile, execute_leaderboard_tournament},
    };

    let mut spec = TournamentSpecFile::from_toml_str(include_str!("../../../tournament/spec.toml"))
        .expect("existing spec");
    spec.apply_cli_overrides(Some("mlp,frankentorch"), Some("17,29"), Some(4), Some(8))
        .expect("explicit Ft CLI entry");
    let build = BuildProvenanceV0::current();
    let constrained = execute_leaderboard_tournament(
        &spec,
        None,
        true,
        &small_world(),
        &build,
        None,
        None,
        true,
        1,
        None,
    )
    .expect_err("the pinned 200-cell profile is not a dense Ft architecture");
    assert!(matches!(
        constrained,
        TournamentError::Publication { reason }
            if reason.contains("observed initial family topology differs")
    ));

    // The shipped opt-in experiment compares architectures without claiming equal cell counts.
    spec =
        TournamentSpecFile::from_toml_str(include_str!("../../../tournament/ft_comparison.toml"))
            .expect("shipped Ft comparison preset");
    spec.apply_cli_overrides(Some("mlp,frankentorch"), Some("17,29"), Some(4), Some(8))
        .expect("bounded explicit comparison");
    let outcome = execute_leaderboard_tournament(
        &spec,
        None,
        true,
        &small_world(),
        &build,
        None,
        None,
        true,
        2,
        None,
    )
    .expect("complete real Ft leaderboard and repeated-execution check");
    assert_eq!(outcome.total_matches, 4);
    assert_eq!(outcome.eligible_rows, 8);
    assert_eq!(outcome.excluded_rows, 0);
    let rows = TournamentResultRow::deserialize_jsonl(&outcome.results_jsonl).expect("result rows");
    let ft_rows: Vec<_> = rows.iter().filter(|row| row.family == "ft").collect();
    assert_eq!(ft_rows.len(), 4);
    assert!(ft_rows.iter().all(|row| {
        row.ticks_run == 4
            && row.initial_genome_digest.len() == 64
            && row
                .warnings
                .iter()
                .any(|warning| warning.contains("validated genome topology"))
    }));
    assert!(
        outcome
            .leaderboard_md
            .contains("Ft counts validated genome")
    );
    assert!(
        outcome
            .leaderboard_md
            .contains("without claiming tick-zero activity")
    );
    assert!(outcome.leaderboard_md.contains("ft-survival_share"));
}

#[test]
fn test_tournament_integration_elo_progression() {
    let mut harness = TournamentHarness::new();
    harness.register_family("mlp");
    harness.register_family("dwraon");
    harness.register_family("assembly");

    let mut scores = HashMap::new();
    scores.insert(
        "mlp".to_owned(),
        FamilyScore {
            survival_share: 0.8,
            biomass_share: 0.7,
            max_generation: 20,
        },
    );
    scores.insert(
        "dwraon".to_owned(),
        FamilyScore {
            survival_share: 0.2,
            biomass_share: 0.3,
            max_generation: 10,
        },
    );

    harness.record_match(MatchResult {
        seed: 100,
        ticks: 1_000,
        family_scores: scores,
    });

    let mlp_rating = harness.ratings.get("mlp").expect("mlp rating");
    let dwraon_rating = harness.ratings.get("dwraon").expect("dwraon rating");

    assert!(mlp_rating.rating > 1_500.0);
    assert!(dwraon_rating.rating < 1_500.0);
    assert_eq!(mlp_rating.wins, 1);
    assert_eq!(dwraon_rating.wins, 0);

    let leaderboard = harness.generate_leaderboard_markdown();
    assert!(leaderboard.contains("mlp"));
    assert!(leaderboard.contains("dwraon"));
    assert!(leaderboard.contains("assembly"));
}

#[test]
fn test_elo_update_symmetry() {
    let mut winner = EloRating::new("winner");
    let mut loser = EloRating::new("loser");

    EloRating::update_elo(&mut winner, &mut loser, 32.0);

    assert!((winner.rating - 1_516.0).abs() < 1e-4);
    assert!((loser.rating - 1_484.0).abs() < 1e-4);
}

#[test]
fn test_rating_multi_axis_clustered_bootstrap_and_markdown() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_test_writer()
        .try_init();

    let spec = TournamentSpec {
        families: vec![MLP_A, DWRAON],
        seeds: vec![101, 102, 103, 104, 105, 106, 107, 108],
        ticks: 200,
        cohort_size: 16,
        order_policy: OrderPolicy::BothAssignments,
        closed: true,
        config_layers: Vec::new(),
    };
    let reports = run_tournament(&spec, &small_world()).expect("run tournament");
    assert_eq!(reports.len(), 16); // 8 seeds * 2 assignments

    let options = RatingOptions {
        bootstrap_replicates: 50, // fast for integration test
        ..RatingOptions::default()
    };
    let rating_table = rate_reports(&reports, &options).expect("rate reports");

    // Verify rating axes
    let survival = rating_table
        .axis(RatingAxis::SurvivalShare)
        .or_else(|| {
            panic!(
                "survival share ratings not Rated; outcome: {:?}",
                rating_table.axes.get(&RatingAxis::SurvivalShare)
            )
        })
        .unwrap();
    assert_eq!(survival.n_matches, 16);
    assert_eq!(survival.n_seeds, 8);
    assert!(survival.converged);
    assert_eq!(survival.ratings.len(), 2);

    let mlp_rating = survival.ratings.get(&MLP_A).expect("mlp rating");
    let dwraon_rating = survival.ratings.get(&DWRAON).expect("dwraon rating");

    // Bradley-Terry theta zero-mean anchor check
    let mean_theta = (mlp_rating.theta + dwraon_rating.theta) / 2.0;
    assert!(
        mean_theta.abs() < 1e-6,
        "mean theta should be 0: {mean_theta}"
    );

    // Elo transform check: elo = 400 * theta / ln(10) + 1500
    let expected_mlp_elo = 400.0 * mlp_rating.theta / std::f64::consts::LN_10 + 1500.0;
    assert!((mlp_rating.elo - expected_mlp_elo).abs() < 1e-4);

    // Markdown leaderboard generation
    let md = rating_table.generate_markdown();
    assert!(md.contains("# ScriptBots Multi-Axis Brain Family Tournament Leaderboard"));
    assert!(md.contains("## Axis: survival_share (`survival_share`)"));
    assert!(md.contains("## Axis: biomass_share (`biomass_share`)"));
    assert!(md.contains("## Axis: mean_lineage_depth (`mean_lineage_depth`)"));
    assert!(md.contains("## Axis: time_to_extinction (`time_to_extinction`)"));
    assert!(md.contains("## Axis: aggregate_score (`aggregate_score`)"));
    assert!(md.contains("novelty_coverage data is absent or incomplete"));
}

#[test]
fn test_rate_outcomes_degenerate_inputs() {
    let options = RatingOptions::default();

    // 1. Empty matches -> error
    let empty_res = TournamentHarness::rate_outcomes(&[], &options);
    assert_eq!(empty_res, Err(RatingError::EmptyMatches));

    // 2. Single family -> error
    let mut outcome = MatchOutcome {
        match_id: scriptbots_app::tournament::MatchId(1),
        seed: 42,
        ticks_run: 100,
        spawn_order_index: 0,
        spawn_order: vec![MLP_A],
        per_family: std::collections::BTreeMap::new(),
        warnings: Vec::new(),
    };
    outcome.set_family(
        MLP_A,
        scriptbots_app::tournament::FamilyOutcome {
            survival_share: 1.0,
            biomass_share: 1.0,
            mean_lineage_depth: 1.0,
            max_lineage_depth: 1,
            extinct_at: None,
            novelty_coverage: None,
        },
    );
    let single_fam_res = TournamentHarness::rate_outcomes(&[outcome], &options);
    assert_eq!(
        single_fam_res,
        Err(RatingError::TooFewFamilies { families: 1 })
    );
}
