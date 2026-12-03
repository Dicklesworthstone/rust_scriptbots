//! Continuous planar contact for the interactive creature chassis.
//!
//! A tick admits each requested motion in stable agent order. A body sweeps
//! against the current occupancy, reflects the unused normal motion at the
//! first contact, and sweeps once more. Even crowded motion starts and ends
//! in a valid configuration. Periodic cells keep the same rule at map seams.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::suboptimal_flops,
    reason = "grid cells use bounded integer indices and contact uses deterministic f64 arithmetic before writing the f32 world coordinates"
)]

use std::collections::HashMap;

use crate::{Position, ScriptBotsConfig, validated_world_unit_f32};

/// Conservative horizontal radius of the chassis and wheels on slopes,
/// relative to the visual creature scale.
pub const BODY_CONTACT_RADIUS_FACTOR: f32 = 1.6;

const RESTITUTION: f64 = 0.30;
const SPAWN_RINGS: i32 = 4;
type Point = [f64; 2];
type Cell = [i64; 2];

struct Hit {
    time: f64,
    index: usize,
    center: Point,
}

pub struct ContactSpace {
    size: Point,
    diameter: f64,
    separation: f64,
    cells_per_axis: Cell,
    cell_width: Point,
    positions: Vec<Position>,
    buckets: HashMap<Cell, Vec<usize>>,
}

impl ContactSpace {
    pub(crate) fn new(size: [f32; 2], creature_radius: f32) -> Self {
        let size = size.map(f64::from);
        let diameter =
            2.0 * f64::from(BODY_CONTACT_RADIUS_FACTOR) * f64::from(creature_radius.max(1.0));
        // Cover both axes' rounding when an exact contact returns to f32.
        let separation = diameter + size[0].max(size[1]) * f64::from(2.0 * f32::EPSILON);
        let cells_per_axis = size.map(|length| (length / separation).floor().max(1.0) as i64);
        let cell_width = [
            size[0] / cells_per_axis[0] as f64,
            size[1] / cells_per_axis[1] as f64,
        ];
        Self {
            size,
            diameter,
            separation,
            cells_per_axis,
            cell_width,
            positions: Vec::new(),
            buckets: HashMap::new(),
        }
    }

    pub(crate) fn with_positions(size: [f32; 2], radius: f32, positions: &[Position]) -> Self {
        let mut space = Self::new(size, radius);
        space.positions.reserve(positions.len());
        for &position in positions {
            space.insert(position);
        }
        space
    }

    fn point(position: Position) -> Point {
        [f64::from(position.x), f64::from(position.y)]
    }

    fn lower_cell(&self, point: Point) -> Cell {
        [
            (point[0] / self.cell_width[0]).floor() as i64,
            (point[1] / self.cell_width[1]).floor() as i64,
        ]
    }

    const fn wrap_cell(&self, cell: Cell) -> Cell {
        [
            cell[0].rem_euclid(self.cells_per_axis[0]),
            cell[1].rem_euclid(self.cells_per_axis[1]),
        ]
    }

    fn wrap_position(&self, point: Point) -> Position {
        fn axis(value: f64, extent: f64) -> f32 {
            let normalized = value.rem_euclid(extent) as f32;
            if f64::from(normalized) >= extent {
                0.0
            } else {
                normalized
            }
        }
        Position::new(axis(point[0], self.size[0]), axis(point[1], self.size[1]))
    }

    pub(crate) fn insert(&mut self, position: Position) {
        let cell = self.wrap_cell(self.lower_cell(Self::point(position)));
        self.buckets
            .entry(cell)
            .or_default()
            .push(self.positions.len());
        self.positions.push(position);
    }

    fn replace(&mut self, index: usize, position: Position) {
        let before = self.wrap_cell(self.lower_cell(Self::point(self.positions[index])));
        let after = self.wrap_cell(self.lower_cell(Self::point(position)));
        if before != after {
            if let Some(bucket) = self.buckets.get_mut(&before) {
                if let Some(slot) = bucket.iter().position(|&owner| owner == index) {
                    bucket.swap_remove(slot);
                }
                if bucket.is_empty() {
                    self.buckets.remove(&before);
                }
            }
            self.buckets.entry(after).or_default().push(index);
        }
        self.positions[index] = position;
    }

    fn visit(&self, from: Point, to: Point, radius: f64, mut visitor: impl FnMut(usize, Position)) {
        let [x0, y0] = self.lower_cell([from[0].min(to[0]) - radius, from[1].min(to[1]) - radius]);
        let [x1, y1] = self.lower_cell([from[0].max(to[0]) + radius, from[1].max(to[1]) + radius]);
        let columns = x1
            .saturating_sub(x0)
            .saturating_add(1)
            .min(self.cells_per_axis[0]);
        let rows = y1
            .saturating_sub(y0)
            .saturating_add(1)
            .min(self.cells_per_axis[1]);
        let population = i64::try_from(self.positions.len()).unwrap_or(i64::MAX);
        if columns.saturating_mul(rows) > population {
            for (index, &position) in self.positions.iter().enumerate() {
                visitor(index, position);
            }
            return;
        }
        for y in y0..y0 + rows {
            for x in x0..x0 + columns {
                if let Some(bucket) = self.buckets.get(&self.wrap_cell([x, y])) {
                    for &index in bucket {
                        visitor(index, self.positions[index]);
                    }
                }
            }
        }
    }

    fn delta(&self, target: Point, origin: Point) -> Point {
        fn short(value: f64, extent: f64) -> f64 {
            (value + extent * 0.5).rem_euclid(extent) - extent * 0.5
        }
        [
            short(target[0] - origin[0], self.size[0]),
            short(target[1] - origin[1], self.size[1]),
        ]
    }

    fn unobstructed(&self, position: Position, separation: f64) -> bool {
        let point = Self::point(position);
        let mut clear = true;
        self.visit(point, point, separation, |_, neighbor| {
            let delta = self.delta(Self::point(neighbor), point);
            clear &= dot(delta, delta) >= separation * separation;
        });
        clear
    }

    pub(crate) fn place(&self, desired: Position) -> Option<Position> {
        self.place_in(desired, |_| true)
    }

    pub(crate) fn place_in(
        &self,
        desired: Position,
        permitted: impl Fn(Position) -> bool,
    ) -> Option<Position> {
        let desired = self.wrap_position(Self::point(desired));
        let point = Self::point(desired);
        if permitted(desired) && self.unobstructed(desired, self.separation) {
            return Some(desired);
        }
        // Stable square rings around the requested position avoid rerolling
        // the world RNG and keep failed placement bounded in a full crowd.
        for ring in 1..=SPAWN_RINGS {
            for y in -ring..=ring {
                for x in -ring..=ring {
                    if x.abs().max(y.abs()) != ring {
                        continue;
                    }
                    let spacing = self.separation * 1.001;
                    let position = self.wrap_position([
                        point[0] + f64::from(x) * spacing,
                        point[1] + f64::from(y) * spacing,
                    ]);
                    if permitted(position) && self.unobstructed(position, self.separation) {
                        return Some(position);
                    }
                }
            }
        }
        None
    }

    pub(crate) fn admits_existing(&self, position: Position) -> bool {
        // A reconstructed contact can round fractionally inside the solver's
        // padded radius while still being outside the physical footprint.
        let [x, y] = Self::point(position);
        (0.0..self.size[0]).contains(&x)
            && (0.0..self.size[1]).contains(&y)
            && self.unobstructed(position, self.diameter)
    }

    fn sweep(&self, index: usize, from: Point, travel: Point) -> Option<Hit> {
        let end = offset(from, travel, 1.0);
        let mid = offset(from, travel, 0.5);
        let travel_sq = dot(travel, travel);
        let separation_sq = self.separation * self.separation;
        let reach = [
            travel[0].abs() * 0.5 + self.separation,
            travel[1].abs() * 0.5 + self.separation,
        ];
        let periodic_x = i32::from(reach[0] >= self.size[0] * 0.5);
        let periodic_y = i32::from(reach[1] >= self.size[1] * 0.5);
        let mut first: Option<Hit> = None;
        self.visit(from, end, self.separation, |other, position| {
            if other == index {
                return;
            }
            let nearest = self.delta(Self::point(position), mid);
            let center = offset(mid, nearest, 1.0);
            // A short sweep plus the contact diameter can straddle the
            // half-period plane in a small arena. Check both periodic images.
            for y in -periodic_y..=periodic_y {
                for x in -periodic_x..=periodic_x {
                    let image = [
                        center[0] + f64::from(x) * self.size[0],
                        center[1] + f64::from(y) * self.size[1],
                    ];
                    if (image[0] - mid[0]).abs() > reach[0] || (image[1] - mid[1]).abs() > reach[1]
                    {
                        continue;
                    }
                    let relative = [image[0] - from[0], image[1] - from[1]];
                    let approach = dot(relative, travel);
                    if approach <= 0.0 {
                        continue;
                    }
                    let gap = dot(relative, relative) - separation_sq;
                    let approach_squared = approach * approach;
                    let discriminant = approach_squared - travel_sq * gap;
                    if discriminant <= 0.0 {
                        continue;
                    }
                    let time = gap.max(0.0) / (approach + discriminant.sqrt());
                    if time <= 1.0
                        && first.as_ref().is_none_or(|hit| {
                            time.total_cmp(&hit.time)
                                .then(other.cmp(&hit.index))
                                .is_lt()
                        })
                    {
                        first = Some(Hit {
                            time,
                            index: other,
                            center: image,
                        });
                    }
                }
            }
        });
        first
    }

    pub(crate) fn move_body(&mut self, index: usize, desired: Position) -> Position {
        let from = Self::point(self.positions[index]);
        let travel = self.delta(Self::point(desired), from);
        if dot(travel, travel) == 0.0 {
            return self.positions[index];
        }
        let next = if let Some(hit) = self.sweep(index, from, travel) {
            let contact = offset(from, travel, hit.time);
            let normal = [contact[0] - hit.center[0], contact[1] - hit.center[1]];
            let mut remainder = travel.map(|component| component * (1.0 - hit.time));
            let impulse = dot(remainder, normal) * (1.0 + RESTITUTION) / dot(normal, normal);
            // The portable min gives a -0 impulse the browser build's sign (bd-hbf6).
            remainder = offset(remainder, normal, -crate::portable_min_f64(impulse, 0.0));
            // A reflection can redirect a long movement along a short world
            // dimension. Keep each swept leg inside a unique half-period.
            let reach = 1.0_f64
                .min(self.size[0] * 0.5 / remainder[0].abs())
                .min(self.size[1] * 0.5 / remainder[1].abs());
            let remainder = remainder.map(|component| component * reach);
            let fraction = self
                .sweep(index, contact, remainder)
                .map_or(1.0, |next| next.time);
            self.wrap_position(offset(contact, remainder, fraction))
        } else {
            self.wrap_position(Self::point(desired))
        };
        self.replace(index, next);
        next
    }
}

/// Per-creature visible spike limits in input order and world units.
///
/// Each cone stays inside half the nearest center
/// separation, so two extended tips cannot cross. The simulation's requested
/// extension and combat reach are independent of this drawing clearance.
#[must_use]
pub fn solid_spike_tip_limits(
    config: &ScriptBotsConfig,
    poses: impl IntoIterator<Item = (Position, f32)>,
) -> Option<Vec<Option<f32>>> {
    if !config.locomotion_model.has_solid_contacts() {
        return None;
    }
    let size = [
        validated_world_unit_f32(config.world_width),
        validated_world_unit_f32(config.world_height),
    ];
    let radius = config.bot_radius.max(1.0);
    let mut space = ContactSpace::new(size, radius);
    let mut extensions = Vec::new();
    for (position, extension) in poses {
        space.insert(position);
        extensions.push(extension);
    }
    Some(
        space
            .positions
            .iter()
            .zip(extensions)
            .enumerate()
            .map(|(index, (&position, extension))| {
                let point = ContactSpace::point(position);
                // The rest tip is at 2.295 radii. Leave margin for its vertical offset
                // and use an f64 bound even for large imported actuator values.
                let search = 2.0 * (2.35 * f64::from(radius) + f64::from(extension.max(0.0)));
                let mut nearest_sq = search * search;
                space.visit(point, point, search, |other, neighbor| {
                    if other != index {
                        let delta = space.delta(ContactSpace::point(neighbor), point);
                        nearest_sq = nearest_sq.min(dot(delta, delta));
                    }
                });
                (nearest_sq < search * search).then(|| {
                    let margin = space.separation - space.diameter;
                    (0.5 * nearest_sq.sqrt() - margin).max(0.0) as f32
                })
            })
            .collect(),
    )
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn offset(point: Point, travel: Point, time: f64) -> Point {
    [point[0] + travel[0] * time, point[1] + travel[1] * time]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_contacts_stop_fast_and_periodic_sweeps() {
        for (first, second, desired) in [(20.0, 50.0, 67.0), (98.0, 9.0, 35.0)] {
            let start = Position::new(first, 50.0);
            let neighbor = Position::new(second, 50.0);
            let mut space = ContactSpace::with_positions([100.0, 100.0], 2.0, &[start, neighbor]);
            let stop = space.move_body(0, Position::new(desired, 50.0));
            let to_neighbor = space.delta(ContactSpace::point(neighbor), ContactSpace::point(stop));
            assert!(
                to_neighbor[0] >= 6.4,
                "{start:?} -> {stop:?} through {neighbor:?}"
            );
            assert!(
                (stop.x - desired).abs() > 1.0,
                "continued past the impact at wheel speed"
            );
            let from = ContactSpace::point(start);
            let travel = space.delta([f64::from(desired), 50.0], from)[0];
            let gap = space.delta(ContactSpace::point(neighbor), from)[0] - space.separation;
            let after_bounce = space.separation + (travel - gap) * RESTITUTION;
            assert!(
                (to_neighbor[0] - after_bounce).abs() < 0.00002,
                "expected a rebound to {after_bounce}, got {}",
                to_neighbor[0],
            );
        }
    }

    #[test]
    fn solid_contacts_keep_glancing_motion() {
        let mut space = ContactSpace::with_positions(
            [100.0, 100.0],
            2.0,
            &[Position::new(20.0, 44.0), Position::new(40.0, 50.0)],
        );
        let next = space.move_body(0, Position::new(60.0, 44.0));
        assert!(next.x > 45.0 && next.y < 44.0, "{next:?}");
    }

    #[test]
    fn solid_contacts_block_a_full_spawn_ring_without_inserting() {
        let mut space = ContactSpace::new([100.0, 100.0], 2.0);
        let center = Position::new(50.0, 50.0);
        for _ in 0..81 {
            let placed = space.place(center).expect("one free spawn slot");
            assert!(space.admits_existing(placed));
            space.insert(placed);
        }
        assert!(space.place(center).is_none());
        assert_eq!(space.positions.len(), 81);
    }

    #[test]
    fn solid_contacts_remain_separate_under_dense_repeated_motion() {
        let mut space = ContactSpace::new([73.0, 101.0], 2.0);
        for _ in 0..65 {
            let position = space
                .place(Position::new(2.0, 99.0))
                .expect("free placement");
            space.insert(position);
        }
        for tick in 0..30 {
            for index in 0..space.positions.len() {
                let pos = space.positions[index];
                let x = ((tick * 13 + index * 17) % 35) as f64 - 17.0;
                let y = ((tick * 11 + index * 23) % 53) as f64 - 26.0;
                let desired = space.wrap_position(offset(ContactSpace::point(pos), [x, y], 1.0));
                space.move_body(index, desired);
            }
            for (index, first) in space.positions.iter().enumerate() {
                for second in &space.positions[index + 1..] {
                    let dx = f64::from((first.x - second.x).abs());
                    let dy = f64::from((first.y - second.y).abs());
                    assert!(
                        dx.min(73.0 - dx).hypot(dy.min(101.0 - dy)) >= space.diameter,
                        "overlap at tick {tick}: {first:?} and {second:?}",
                    );
                }
            }
        }
    }

    #[test]
    fn solid_contacts_preserve_exact_checkpoint_continuation() {
        use crate::{
            AgentData, BrainRegistry, LocomotionModel, ScriptBotsConfig, WorldCheckpointV1,
            WorldState,
        };

        let config = ScriptBotsConfig {
            locomotion_model: LocomotionModel::Solid,
            persistence_interval: 0,
            world_width: 200,
            world_height: 120,
            food_cell_size: 5,
            bot_radius: 3.0,
            rng_seed: Some(42),
            ..ScriptBotsConfig::default()
        };
        let mut world = WorldState::new(config).unwrap();
        for _ in 0..16 {
            world
                .try_spawn_agent(AgentData {
                    position: Position::new(100.0, 60.0),
                    ..AgentData::default()
                })
                .unwrap();
        }
        let original = world.checkpoint_v1().unwrap();
        let encoded = original.encode().unwrap();
        let checkpoint = WorldCheckpointV1::decode(&encoded).unwrap();
        let restored =
            WorldState::restore_checkpoint_v1(&checkpoint, BrainRegistry::default()).unwrap();
        assert_eq!(restored.config().locomotion_model, LocomotionModel::Solid);
        assert_eq!(restored.checkpoint_v1().unwrap().encode().unwrap(), encoded);
    }

    #[test]
    fn solid_contacts_keep_opposing_spike_envelopes_separate() {
        let config = ScriptBotsConfig {
            locomotion_model: crate::LocomotionModel::Solid,
            ..ScriptBotsConfig::default()
        };
        let tips = solid_spike_tip_limits(
            &config,
            [
                (Position::new(20.0, 30.0), 9.0),
                (Position::new(54.0, 30.0), 6.0),
                (Position::new(1000.0, 30.0), 9.0),
            ],
        )
        .unwrap();
        let first = tips[0].unwrap();
        let second = tips[1].unwrap();
        assert!(first >= 16.0 && second >= 16.0);
        assert!(first + second < 34.0);
        assert!(tips[2].is_none());
    }
}
