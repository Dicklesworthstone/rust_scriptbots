//! Offline, island-qualified parentage through the recorder's migration barriers.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use clap::Args;
use scriptbots_core::{AgentUid, BirthOrigin};
use scriptbots_runtime::{IslandId, RunId};
use scriptbots_storage::{ArchipelagoMigrationRecord, PersistedAncestryBirth, StorageReader};
use serde::Serialize;

use super::{RecordedArchipelagoManifest, read_archipelago_migrations};

const MAX_IDENTITIES: usize = 4096;

/// Inspect one organism's ancestry across the islands of a recorded run.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct TraceArchipelagoArgs {
    /// Finished database produced by --run-archipelago.
    #[arg(value_name = "DB")]
    pub db: PathBuf,
    /// Required when several runs share the database.
    #[arg(long)]
    pub run_id: Option<RunId>,
    /// Island that issued the selected local UID.
    #[arg(long)]
    pub island_id: u32,
    /// Local agent UID, as recorded on this island.
    #[arg(long)]
    pub agent_uid: u64,
    /// Refuse a pedigree larger than this many distinct local identities (1..=4096).
    #[arg(long, default_value_t = MAX_IDENTITIES)]
    pub max_agents: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
struct Identity {
    island_id: u32,
    agent_uid: u64,
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Entry {
    Arrival {
        origin: BirthOrigin,
        parents: Vec<Identity>,
    },
    Migration {
        sequence: u64,
        source: Identity,
    },
}

#[derive(Debug, Serialize)]
struct Node {
    identity: Identity,
    tick: u64,
    entry: Entry,
}

impl Node {
    // At the same tick all local transitions precede the ordered barrier moves.
    fn order(&self) -> (u64, u8, u64, Identity) {
        match &self.entry {
            Entry::Arrival { .. } => (self.tick, 0, self.identity.agent_uid, self.identity),
            Entry::Migration { sequence, .. } => (self.tick, 1, *sequence, self.identity),
        }
    }

    fn predecessors(&self) -> &[Identity] {
        match &self.entry {
            Entry::Arrival { parents, .. } => parents,
            Entry::Migration { source, .. } => std::slice::from_ref(source),
        }
    }
}

#[derive(Debug, Serialize)]
struct RootShare {
    identity: Identity,
    origin: BirthOrigin,
    expected_pedigree_share: f64,
}

#[derive(Debug, Serialize)]
struct Report {
    schema: &'static str,
    run_id: RunId,
    manifest_digest: String,
    selected: Identity,
    recorded_through_tick: u64,
    nodes: Vec<Node>,
    roots: Vec<RootShare>,
}

struct MovementIndex {
    incoming: BTreeMap<Identity, (u64, u64, Identity)>,
    departing_at: BTreeMap<Identity, u64>,
}

impl MovementIndex {
    fn new(records: Vec<ArchipelagoMigrationRecord>) -> Result<Self> {
        let mut incoming = BTreeMap::new();
        let mut departing_at = BTreeMap::new();
        for record in records {
            let source = Identity {
                island_id: record.island_id_from,
                agent_uid: record.agent_uid,
            };
            let destination = Identity {
                island_id: record.island_id_to,
                agent_uid: record.agent_uid_to,
            };
            ensure!(
                departing_at.insert(source, record.tick).is_none(),
                "multiple departures for {source:?}"
            );
            ensure!(
                incoming
                    .insert(destination, (record.tick, record.seq, source))
                    .is_none(),
                "multiple migrations claim destination {destination:?}"
            );
        }
        Ok(Self {
            incoming,
            departing_at,
        })
    }

    fn node(
        &self,
        id: Identity,
        arrival: Option<PersistedAncestryBirth>,
        horizon: u64,
    ) -> Result<Node> {
        if let Some(&(tick, sequence, source)) = self.incoming.get(&id) {
            if let Some(row) = arrival {
                ensure!(
                    row.tick.0 == tick
                        && row.origin == BirthOrigin::Injected
                        && row.parent_a.is_none()
                        && row.parent_b.is_none(),
                    "arrival for {id:?} conflicts with migration at tick {tick}"
                );
            } else {
                // The terminal barrier is applied after its last persistence batch.
                ensure!(
                    tick == horizon,
                    "missing migrant arrival for {id:?} at tick {tick}"
                );
            }
            return Ok(Node {
                identity: id,
                tick,
                entry: Entry::Migration { sequence, source },
            });
        }
        let row =
            arrival.with_context(|| format!("no recorded arrival or migration for {id:?}"))?;
        let parents: Vec<_> = [row.parent_a, row.parent_b]
            .into_iter()
            .flatten()
            .map(|uid| Identity {
                island_id: id.island_id,
                agent_uid: uid.0,
            })
            .collect();
        ensure!(
            row.tick.0 <= horizon,
            "arrival for {id:?} exceeds recorded horizon"
        );
        ensure!(
            parents.len() != 2 || parents[0] != parents[1],
            "duplicate parent for {id:?}"
        );
        ensure!(
            row.origin != BirthOrigin::Born || !parents.is_empty(),
            "demographic birth lacks a recorded parent for {id:?}"
        );
        for parent in &parents {
            ensure!(
                parent.agent_uid < id.agent_uid
                    && self
                        .departing_at
                        .get(parent)
                        .is_none_or(|&departed| departed >= row.tick.0),
                "parent {parent:?} unavailable at arrival of {id:?}"
            );
        }
        Ok(Node {
            identity: id,
            tick: row.tick.0,
            entry: Entry::Arrival {
                origin: row.origin,
                parents,
            },
        })
    }
}

fn trace(
    selected: Identity,
    limit: usize,
    mut read: impl FnMut(Identity) -> Result<Node>,
) -> Result<(Vec<Node>, Vec<RootShare>)> {
    let mut stack = vec![selected];
    let mut seen = BTreeSet::from([selected]);
    let mut nodes = Vec::new();
    while let Some(id) = stack.pop() {
        let node = read(id)?;
        for &parent in node.predecessors() {
            if seen.insert(parent) {
                ensure!(
                    seen.len() <= limit,
                    "pedigree exceeds the {limit}-identity limit"
                );
                stack.push(parent);
            }
        }
        nodes.push(node);
    }
    nodes.sort_by_key(Node::order);
    let orders: BTreeMap<_, _> = nodes
        .iter()
        .map(|node| (node.identity, node.order()))
        .collect();
    let mut weights = BTreeMap::from([(selected, 1.0)]);
    let mut roots = Vec::new();
    for node in nodes.iter().rev() {
        let weight = weights
            .remove(&node.identity)
            .context("impossible pedigree chronology")?;
        let parents = node.predecessors();
        if let Entry::Arrival { origin, .. } = &node.entry
            && parents.is_empty()
        {
            roots.push(RootShare {
                identity: node.identity,
                origin: *origin,
                expected_pedigree_share: weight,
            });
            continue;
        }
        let share = if parents.len() == 2 {
            weight * 0.5
        } else {
            weight
        };
        ensure!(
            share > 0.0,
            "pedigree is too deep for representable root shares"
        );
        for parent in parents {
            ensure!(
                orders[parent] < node.order(),
                "noncausal pedigree link from {:?} to {parent:?}",
                node.identity
            );
            *weights.entry(*parent).or_default() += share;
        }
    }
    roots.sort_by_key(|root| root.identity);
    Ok((nodes, roots))
}

fn report(reader: &StorageReader, selected: Identity, limit: usize) -> Result<Report> {
    let record = reader.run_manifest()?;
    let mut document: serde_json::Value = serde_json::from_str(&record.manifest_json)?;
    let extension = document
        .as_object_mut()
        .and_then(|object| object.remove("archipelago"))
        .context("run has no recorded archipelago construction")?;
    let metadata: RecordedArchipelagoManifest = serde_json::from_value(extension)?;
    ensure!(
        metadata.schema == "scriptbots.recorded-archipelago.v1"
            && metadata.barrier_interval == 1
            && metadata.tick_summary_phase == "before_migration"
            && metadata.membership_phase == "after_migration"
            && metadata.science_storage == "complete_barriers"
            && metadata.host_journal == "committed_volatile"
            && metadata.ticks > 0,
        "unsupported archipelago recording contract"
    );
    let catalog = reader.island_catalog(scriptbots_runtime::archipelago::MAX_ISLANDS, None)?;
    let islands: BTreeSet<_> = metadata.islands.iter().map(|island| island.id).collect();
    ensure!(
        !catalog.truncated
            && islands.len() == metadata.island_count
            && metadata.islands.len() == islands.len()
            && catalog.islands.len() == islands.len()
            && catalog.islands.iter().all(|island| island.configured
                && islands.contains(&island.island_id)
                && island.tick_count == metadata.ticks
                && island.last_tick == Some(metadata.ticks)),
        "island evidence does not cover the declared recording"
    );
    ensure!(
        islands.contains(&IslandId(selected.island_id)),
        "unknown selected island"
    );
    let migrations = MovementIndex::new(read_archipelago_migrations(
        reader,
        &islands,
        metadata.ticks,
    )?)?;
    let (nodes, roots) = trace(selected, limit, |id| {
        let arrival = reader.recorded_arrival(IslandId(id.island_id), AgentUid(id.agent_uid))?;
        migrations.node(id, arrival, metadata.ticks)
    })?;
    Ok(Report {
        schema: "scriptbots.archipelago-pedigree.v1",
        run_id: reader.run_id(),
        manifest_digest: record.manifest_digest()?,
        selected,
        recorded_through_tick: metadata.ticks,
        nodes,
        roots,
    })
}

/// Emit an offline pedigree as deterministic JSON. Each movement keeps the entire
/// pedigree weight, while two recorded parents share it equally.
pub fn trace_archipelago(args: &TraceArchipelagoArgs) -> Result<()> {
    ensure!(
        (1..=MAX_IDENTITIES).contains(&args.max_agents),
        "max-agents must be in 1..={MAX_IDENTITIES}"
    );
    let path = args.db.to_str().context("database path is not UTF-8")?;
    let reader = match args.run_id {
        Some(id) => StorageReader::open_finished_for_run(path, id),
        None => StorageReader::open_finished(path),
    }?;
    let selected = Identity {
        island_id: args.island_id,
        agent_uid: args.agent_uid,
    };
    let report = report(&reader, selected, args.max_agents)?;
    reader.close()?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_ancestors_regain_weight_across_branches_and_migration() -> Result<()> {
        let id = |island_id, agent_uid| Identity {
            island_id,
            agent_uid,
        };
        let remote = id(1, 1);
        let local = id(2, 1); // Same UID as a distinct organism on island 1.
        let moved = id(2, 2);
        let child = id(2, 3);
        let focal = id(2, 4);
        let (_, roots) = trace(focal, 5, |identity| {
            let (tick, entry) = if identity == local || identity == remote {
                (
                    0,
                    Entry::Arrival {
                        origin: BirthOrigin::Seeded,
                        parents: vec![],
                    },
                )
            } else if identity == moved {
                (
                    1,
                    Entry::Migration {
                        sequence: 0,
                        source: remote,
                    },
                )
            } else if identity == child {
                (
                    2,
                    Entry::Arrival {
                        origin: BirthOrigin::Born,
                        parents: vec![local, moved],
                    },
                )
            } else {
                (
                    3,
                    Entry::Arrival {
                        origin: BirthOrigin::Born,
                        parents: vec![child, moved],
                    },
                )
            };
            Ok(Node {
                identity,
                tick,
                entry,
            })
        })?;
        assert_eq!(roots.len(), 2);
        assert_eq!(roots[0].identity, remote);
        assert_eq!(roots[0].expected_pedigree_share, 0.75);
        assert_eq!(roots[1].identity, local);
        assert_eq!(roots[1].expected_pedigree_share, 0.25);
        Ok(())
    }

    #[test]
    fn a_movement_only_arrival_requires_the_terminal_barrier() {
        let source = Identity {
            island_id: 3,
            agent_uid: 1,
        };
        let incoming = Identity {
            island_id: 7,
            agent_uid: 1,
        };
        let index = MovementIndex {
            incoming: BTreeMap::from([(incoming, (4, 0, source))]),
            departing_at: BTreeMap::from([(source, 4)]),
        };
        assert!(index.node(incoming, None, 5).is_err());
        assert!(index.node(incoming, None, 4).is_ok());
        assert!(index.node(source, None, 4).is_err());
    }
}
