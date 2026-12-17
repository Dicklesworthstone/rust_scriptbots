//! Scoped inputs for deterministic offline soundtracks.

use super::{
    AudioTimeline, Connection, IslandId, RunId, Storage, StorageError, StorageReader, checked_u32,
    checked_u64, decode, decode_hex_u64, encode_u64, require_island_zero_science_for_run,
    select_science_island_for_run, sqlite_run_id,
};
use scriptbots_core::audio::{AudioFrame, MAX_SPATIAL_EVENTS};
use std::collections::BTreeMap;

const CHUNK_TICKS: u64 = 1024;
const MAX_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;

fn invalid(context: &'static str, reason: impl ToString) -> StorageError {
    StorageError::InvalidData {
        context,
        reason: reason.to_string(),
    }
}

fn audio_transaction<T>(
    connection: &Connection,
    operation: impl FnOnce() -> Result<T, StorageError>,
) -> Result<T, StorageError> {
    if connection.in_transaction() {
        // Reuse the caller's snapshot. Only the transaction owner may release it.
        return operation();
    }
    connection.execute("BEGIN DEFERRED")?;
    let result = operation().and_then(|value| {
        connection.execute("COMMIT")?;
        Ok(value)
    });
    if result.is_err() && connection.in_transaction() {
        connection.execute("ROLLBACK")?;
    }
    result
}

impl AudioTimeline {
    fn header(
        connection: &Connection,
        run_id: RunId,
        island_id: Option<u32>,
        from_tick: u64,
        to_tick: u64,
    ) -> Result<Self, StorageError> {
        if from_tick > to_tick {
            return Err(invalid(
                "audio_timeline.range",
                format!("from_tick {from_tick} > to_tick {to_tick}"),
            ));
        }
        encode_u64("audio_timeline.from_tick", from_tick)?;
        encode_u64("audio_timeline.to_tick", to_tick)?;
        let row = connection.query_row_with_params(
            "SELECT root_seed_hex, normalized_config_json, config_digest FROM runs WHERE run_id = ?1",
            &[sqlite_run_id(run_id)],
        )?;
        let seed: String = decode(&row, 0, "runs.root_seed_hex")?;
        let config: String = decode(&row, 1, "runs.normalized_config_json")?;
        let config: serde_json::Value = serde_json::from_str(&config)
            .map_err(|error| invalid("runs.normalized_config_json", error))?;
        if !config.is_object() {
            return Err(invalid("runs.normalized_config_json", "expected an object"));
        }
        // A run without a presentation clock uses the historical 60 Hz playback rate.
        if config
            .get("simulation")
            .is_some_and(|simulation| !simulation.is_object())
        {
            return Err(invalid(
                "runs.normalized_config_json",
                "expected simulation settings to be an object",
            ));
        }
        let tick_rate = match config.pointer("/simulation/target_ticks_per_second") {
            None => 60,
            Some(value) => value.as_u64().filter(|rate| *rate > 0).ok_or_else(|| {
                invalid(
                    "audio_timeline.tick_rate",
                    "expected a positive integer tick rate",
                )
            })?,
        };
        Ok(Self {
            schema_version: if island_id.is_some() { 2 } else { 1 },
            run_id,
            island_id,
            run_seed: decode_hex_u64("runs.root_seed_hex", &seed)?,
            tick_rate,
            mapper_version: 1,
            audio_config_digest: decode(&row, 2, "runs.config_digest")?,
            from_tick,
            to_tick,
            frames: Vec::new(),
        })
    }

    fn artifact_id(&self) -> String {
        match self.island_id {
            Some(island) => format!(
                "audio_timeline:island:{island}:{}:{}",
                self.from_tick, self.to_tick
            ),
            None => format!("audio_timeline:{}:{}", self.from_tick, self.to_tick),
        }
    }

    fn validate_against(&self, expected: &Self) -> Result<(), StorageError> {
        if self.schema_version != expected.schema_version
            || self.mapper_version != expected.mapper_version
            || self.run_id != expected.run_id
            || self.island_id != expected.island_id
            || self.from_tick != expected.from_tick
            || self.to_tick != expected.to_tick
            || self.run_seed != expected.run_seed
            || self.tick_rate != expected.tick_rate
            || self.audio_config_digest != expected.audio_config_digest
        {
            return Err(invalid(
                "audio_timeline.provenance",
                "stored timeline disagrees with its selected run, island, range or playback configuration",
            ));
        }
        if u64::try_from(self.frames.len()).ok() != Some(expected.to_tick - expected.from_tick) {
            return Err(invalid(
                "audio_timeline.frames",
                "expected one frame per requested tick",
            ));
        }
        for (tick, frame) in (self.from_tick..self.to_tick).zip(&self.frames) {
            if frame.tick != tick
                || frame.spike_position_count > MAX_SPATIAL_EVENTS
                || !frame.mean_energy.is_finite()
                || !frame.mean_health.is_finite()
                || !(0.0..=1.0).contains(&frame.herbivore_share)
                || !(0.0..=1.0).contains(&frame.crowding)
                || frame
                    .spike_positions
                    .iter()
                    .any(|p| !p.x.is_finite() || !p.y.is_finite())
            {
                return Err(invalid(
                    "audio_timeline.frames",
                    format!("invalid audio frame at tick {tick}"),
                ));
            }
        }
        Ok(())
    }

    fn cached(&self, connection: &Connection) -> Result<Option<Self>, StorageError> {
        let key = self.artifact_id();
        let args = [sqlite_run_id(self.run_id), key.as_str().into()];
        let records = connection.query_with_params(
            "SELECT tick, kind, size_bytes, length(CAST(metadata_json AS BLOB))
             FROM artifacts WHERE run_id = ?1 AND artifact_id = ?2",
            &args,
        )?;
        let Some(row) = records.first() else {
            return Ok(None);
        };
        let tick = checked_u64("artifacts.tick", decode(row, 0, "artifacts.tick")?)?;
        let kind: String = decode(row, 1, "artifacts.kind")?;
        let declared: i64 = decode(row, 2, "artifacts.size_bytes")?;
        let actual: i64 = decode(row, 3, "artifacts.metadata_json.bytes")?;
        if tick != self.from_tick
            || kind != "audio_timeline"
            || actual != declared
            || usize::try_from(actual)
                .map_or(true, |bytes| bytes == 0 || bytes > MAX_ARTIFACT_BYTES)
        {
            return Err(invalid(
                "audio_timeline.artifact",
                "invalid artifact type, tick or byte length",
            ));
        }
        let row = connection.query_row_with_params(
            "SELECT content_digest, metadata_json FROM artifacts WHERE run_id = ?1 AND artifact_id = ?2", &args,
        )?;
        let digest: String = decode(&row, 0, "artifacts.content_digest")?;
        let payload: String = decode(&row, 1, "artifacts.metadata_json")?;
        if digest != format!("blake3:{}", blake3::hash(payload.as_bytes()).to_hex()) {
            return Err(invalid(
                "audio_timeline.artifact",
                "payload digest mismatch",
            ));
        }
        let timeline: Self = serde_json::from_str(&payload)
            .map_err(|error| invalid("audio_timeline.artifact", error))?;
        timeline.validate_against(self)?;
        Ok(Some(timeline))
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "AudioFrame stores finite f32 observations; narrowed values are checked below"
    )]
    fn reconstruct(
        &mut self,
        connection: &Connection,
        island: IslandId,
    ) -> Result<(), StorageError> {
        let mut from = self.from_tick;
        while from < self.to_tick {
            // Both endpoints were admitted as SQLite INTEGERs, so adding a chunk fits u64.
            let to = (from + CHUNK_TICKS).min(self.to_tick);
            let args = [
                sqlite_run_id(self.run_id),
                i64::from(island.0).into(),
                encode_u64("audio_timeline.from_tick", from)?.into(),
                encode_u64("audio_timeline.to_tick", to)?.into(),
            ];
            let rows = connection.query_with_params(
                "SELECT tick, agent_count, births, deaths, average_energy, average_health
                 FROM tick_summaries WHERE run_id = ?1 AND island_id = ?2 AND tick >= ?3 AND tick < ?4
                 ORDER BY tick", &args,
            )?;
            // FrankenSQLite rejects COALESCE around grouped aggregates. The
            // events key allows just one row per kind, island, run and tick.
            // Keep the canonical counter (even zero) ahead of both aliases
            // regardless of the order in which the engine returns the rows.
            let events = connection.query_with_params(
                "SELECT tick, kind, count FROM events
                 WHERE run_id = ?1 AND island_id = ?2 AND tick >= ?3 AND tick < ?4
                 AND kind IN ('spike_hits', 'spike_hit', 'combat')",
                &args,
            )?;
            let mut hits = BTreeMap::<u64, (Option<u32>, i64)>::new();
            for row in events {
                let tick = checked_u64("events.tick", decode(&row, 0, "events.tick")?)?;
                let kind: String = decode(&row, 1, "events.kind")?;
                let count = checked_u32("events.count", decode(&row, 2, "events.count")?)?;
                let (canonical, aliases) = hits.entry(tick).or_default();
                if kind == "spike_hits" {
                    *canonical = Some(count);
                } else {
                    *aliases += i64::from(count);
                }
            }
            // Grow only for retrieved observations. A huge sparse request fails on its first gap.
            self.frames
                .try_reserve(rows.len())
                .map_err(|error| invalid("audio_timeline.frames", error))?;
            let gap = |tick| {
                invalid(
                    "audio_timeline.gap",
                    format!(
                        "missing tick {tick} in [{}, {})",
                        self.from_tick, self.to_tick
                    ),
                )
            };
            let mut expected = from;
            for row in rows {
                let tick = checked_u64(
                    "tick_summaries.tick",
                    decode(&row, 0, "tick_summaries.tick")?,
                )?;
                if tick != expected {
                    return Err(gap(expected));
                }
                let energy = decode::<f64>(&row, 4, "tick_summaries.average_energy")? as f32;
                let health = decode::<f64>(&row, 5, "tick_summaries.average_health")? as f32;
                if !energy.is_finite() || !health.is_finite() {
                    return Err(invalid(
                        "audio_timeline.frames",
                        format!("non-finite summary at tick {tick}"),
                    ));
                }
                self.frames.push(AudioFrame {
                    tick,
                    population: checked_u32(
                        "tick_summaries.agent_count",
                        decode(&row, 1, "tick_summaries.agent_count")?,
                    )?,
                    births: checked_u32(
                        "tick_summaries.births",
                        decode(&row, 2, "tick_summaries.births")?,
                    )?,
                    deaths: checked_u32(
                        "tick_summaries.deaths",
                        decode(&row, 3, "tick_summaries.deaths")?,
                    )?,
                    spike_hits: match hits.get(&tick) {
                        Some((Some(count), _)) => *count,
                        Some((None, aliases)) => checked_u32("events.count", *aliases)?,
                        None => 0,
                    },
                    mean_energy: energy,
                    mean_health: health,
                    ..AudioFrame::default()
                });
                expected += 1;
            }
            if expected != to {
                return Err(gap(expected));
            }
            from = to;
        }
        Ok(())
    }
}

impl StorageReader {
    /// Load the complete half-open range from an unambiguous island-zero run.
    pub fn load_audio_timeline(
        &self,
        from_tick: u64,
        to_tick: u64,
    ) -> Result<AudioTimeline, StorageError> {
        self.load_audio_timeline_for_island(from_tick, to_tick, None)
    }

    /// Read a single run and island at one database snapshot. A retained timeline takes
    /// precedence over tick/event reconstruction. Legacy run-wide artifacts are eligible
    /// only when the run contains no foreign-island science.
    /// Reconstruction requires a summary at each requested tick. Birth, death and combat
    /// cues use retained counts, which may cover the storage interval ending at that tick.
    pub fn load_audio_timeline_for_island(
        &self,
        from_tick: u64,
        to_tick: u64,
        island: Option<IslandId>,
    ) -> Result<AudioTimeline, StorageError> {
        let connection = self.connection()?;
        audio_transaction(connection, || {
            let selected = select_science_island_for_run(
                connection,
                self.run_id,
                island,
                "audio_timeline.island_scope",
            )?;
            let mut header = AudioTimeline::header(
                connection,
                self.run_id,
                Some(selected.0),
                from_tick,
                to_tick,
            )?;
            if let Some(mut cached) = header.cached(connection)? {
                if island.is_none() {
                    cached.schema_version = 1;
                    cached.island_id = None;
                }
                return Ok(cached);
            }
            if selected.0 == 0 {
                let legacy_safe = if island.is_none() {
                    true
                } else {
                    match require_island_zero_science_for_run(
                        connection,
                        self.run_id,
                        "audio_timeline.legacy_scope",
                    ) {
                        Ok(()) => true,
                        Err(StorageError::InvalidData {
                            context: "audio_timeline.legacy_scope",
                            ..
                        }) => false,
                        Err(other) => return Err(other),
                    }
                };
                if legacy_safe {
                    header.schema_version = 1;
                    header.island_id = None;
                    if let Some(mut cached) = header.cached(connection)? {
                        if island.is_some() {
                            cached.schema_version = 2;
                            cached.island_id = Some(0);
                        }
                        return Ok(cached);
                    }
                    if island.is_some() {
                        header.schema_version = 2;
                        header.island_id = Some(0);
                    }
                }
            }
            header.reconstruct(connection, selected)?;
            Ok(header)
        })
    }
}

impl Storage {
    /// Record a validated timeline against the selected run. Scoped artifacts have an
    /// island-qualified key, so two islands can retain the same tick interval independently.
    pub fn record_audio_timeline(&mut self, timeline: &AudioTimeline) -> Result<(), StorageError> {
        let connection = self.connection()?;
        audio_transaction(connection, || {
            select_science_island_for_run(
                connection,
                self.run_id,
                timeline.island_id.map(IslandId),
                "audio_timeline.island_scope",
            )?;
            let expected = AudioTimeline::header(
                connection,
                self.run_id,
                timeline.island_id,
                timeline.from_tick,
                timeline.to_tick,
            )?;
            timeline.validate_against(&expected)?;
            let key = timeline.artifact_id();
            let json = serde_json::to_string(timeline)
                .map_err(|error| invalid("audio_timeline.serialize", error))?;
            if json.len() > MAX_ARTIFACT_BYTES {
                return Err(invalid(
                    "audio_timeline.artifact",
                    format!("retained artifact exceeds {MAX_ARTIFACT_BYTES} bytes"),
                ));
            }
            let size = i64::try_from(json.len())
                .map_err(|error| invalid("audio_timeline.artifact", error))?;
            let digest = format!("blake3:{}", blake3::hash(json.as_bytes()).to_hex());
            let name = match timeline.island_id {
                None => format!(
                    "artifacts/audio_timeline_{}_{}.json",
                    timeline.from_tick, timeline.to_tick
                ),
                Some(id) => format!(
                    "artifacts/audio_timeline_island_{id}_{}_{}.json",
                    timeline.from_tick, timeline.to_tick
                ),
            };
            connection.execute_with_params(
                "INSERT OR REPLACE INTO artifacts (run_id, artifact_id, tick, kind, path, media_type, size_bytes, content_digest, metadata_json)
                 VALUES (?1, ?2, ?3, 'audio_timeline', ?4, 'application/json', ?5, ?6, ?7)",
                &[sqlite_run_id(self.run_id), key.as_str().into(), encode_u64("audio_timeline.from_tick", timeline.from_tick)?.into(),
                  name.as_str().into(), size.into(), digest.as_str().into(), json.as_str().into()],
            )?;
            // A legacy write on a checked single-island run replaces the same logical
            // window as its scoped zero cache. Keep later reads independent of write order.
            if timeline.island_id.is_none() {
                let scoped = format!(
                    "audio_timeline:island:0:{}:{}",
                    timeline.from_tick, timeline.to_tick
                );
                connection.execute_with_params(
                    "DELETE FROM artifacts WHERE run_id = ?1 AND artifact_id = ?2 AND kind = 'audio_timeline'",
                    &[sqlite_run_id(self.run_id), scoped.as_str().into()],
                )?;
            }
            Ok(())
        })
    }
}
