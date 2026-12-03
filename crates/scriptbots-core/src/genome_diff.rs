//! Protocol-level genome locus addressing and structural diffing (bd-16g.13.1).
//!
//! Evolution in this project happens at a level nothing could observe until now: the
//! genome. This module defines the canonical locus address space ([`Locus`]), the typed
//! delta vocabulary ([`GenomeDelta`]), and the only sanctioned comparison
//! ([`diff_genomes`]) — all computed from protocol envelopes through the family codec's
//! [`BrainFamilyCodec::genome_loci`], never from live brain objects, never by text-diffing
//! serialized dumps. A reordered field must never read as a mutation, and a retarget from
//! 88 to 14 must read as exactly one typed [`GenomeDelta::Retarget`].

use crate::{AgentUid, BrainFamilyCodec, BrainFamilyId, BrainGenomeEnvelope, Tick};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// One addressable genome locus, in canonical order (index order, never a hash walk).
///
/// Two genomes of the same family and schema produce loci in the same order, so the diff
/// is a single aligned pass and its bytes are reproducible on any platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Locus {
    /// Bias of the node with the given index.
    NodeBias(u32),
    /// Damping factor of the node with the given index.
    NodeDamping(u32),
    /// Gain of the node with the given index.
    NodeGain(u32),
    /// Weight of connection `conn` feeding node `node`.
    NodeWeight {
        /// Index of the node that owns the connection.
        node: u32,
        /// Incoming connection slot within the node.
        conn: u8,
    },
    /// Function kind of connection `conn` feeding node `node`.
    NodeKind {
        /// Index of the node that owns the connection.
        node: u32,
        /// Incoming connection slot within the node.
        conn: u8,
    },
    /// Target node of connection `conn` leaving node `node`.
    NodeTarget {
        /// Index of the node that owns the connection.
        node: u32,
        /// Outgoing connection slot within the node.
        conn: u8,
    },
    /// A family-level hyperparameter locus (reserved; families name their own).
    Hyper(u8),
    /// Scalar cell at the given index in an assembly-style genome.
    Cell(u32),
    /// Weight of a dense incoming connection whose slot can exceed 255.
    ///
    /// This separate address preserves the encoding of existing narrow loci.
    NodeWeightWide {
        /// Global index of the node that owns the connection.
        node: u32,
        /// Incoming connection slot within the node.
        conn: u32,
    },
    /// Source node of a dense incoming connection whose slot can exceed 255.
    NodeTargetWide {
        /// Global index of the node that owns the connection.
        node: u32,
        /// Incoming connection slot within the node.
        conn: u32,
    },
}

impl Locus {
    /// The string the UI shows ("node 47 weight 2", "node 130 conn 1 kind").
    #[must_use]
    pub fn human(&self) -> String {
        match *self {
            Self::NodeBias(node) => format!("node {node} bias"),
            Self::NodeDamping(node) => format!("node {node} damping"),
            Self::NodeGain(node) => format!("node {node} gain"),
            Self::NodeWeight { node, conn } => format!("node {node} weight {conn}"),
            Self::NodeKind { node, conn } => format!("node {node} conn {conn} kind"),
            Self::NodeTarget { node, conn } => format!("node {node} conn {conn} target"),
            Self::Hyper(id) => format!("hyperparameter {id}"),
            Self::Cell(index) => format!("cell {index}"),
            Self::NodeWeightWide { node, conn } => format!("node {node} weight {conn}"),
            Self::NodeTargetWide { node, conn } => format!("node {node} conn {conn} target"),
        }
    }
}

/// One decoded locus value. Float comparison for scalars is BITWISE —
/// heredity is an exact claim, and an epsilon-tolerant diff would hide exactly the
/// corruption it exists to find.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LocusValue {
    /// A continuous scalar parameter; compared bitwise via `f32::to_bits`.
    Scalar(f32),
    /// A connection target: the index of the node a connection points at.
    Target(u32),
    /// A connection function-kind tag.
    Kind(u8),
    /// An exact f64 parameter, without narrowing into the f32 scalar vocabulary.
    Scalar64(f64),
}

impl LocusValue {
    /// Return the scalar at its full precision; widening f32 to f64 is exact.
    #[must_use]
    pub fn scalar(self) -> Option<f64> {
        match self {
            Self::Scalar(value) => Some(f64::from(value)),
            Self::Scalar64(value) => Some(value),
            Self::Target(_) | Self::Kind(_) => None,
        }
    }

    /// Whether this value can be represented as a finite scientific observation.
    #[must_use]
    pub const fn is_finite(self) -> bool {
        match self {
            Self::Scalar(value) => value.is_finite(),
            Self::Scalar64(value) => value.is_finite(),
            Self::Target(_) | Self::Kind(_) => true,
        }
    }
}

/// One typed change between two aligned genomes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum GenomeDelta {
    /// A scalar parameter whose bits changed.
    Scalar {
        /// The locus that changed.
        locus: Locus,
        /// Parent value.
        before: f32,
        /// Child value.
        after: f32,
    },
    /// A connection whose target node changed.
    Retarget {
        /// The locus that changed.
        locus: Locus,
        /// Parent target node index.
        before: u32,
        /// Child target node index.
        after: u32,
    },
    /// A connection whose function kind changed.
    KindFlip {
        /// The locus that changed.
        locus: Locus,
        /// Parent kind tag.
        before: u8,
        /// Child kind tag.
        after: u8,
    },
    /// An f64 parameter whose bits changed, including a one-ULP or signed-zero change.
    Scalar64 {
        /// The locus that changed.
        locus: Locus,
        /// Exact parent value.
        before: f64,
        /// Exact child value.
        after: f64,
    },
}

/// The kind of a delta, for the by-kind summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DeltaKind {
    /// Scalar value change.
    Scalar,
    /// Connection retarget.
    Retarget,
    /// Function-kind change.
    KindFlip,
}

/// Aggregate diff statistics, computed in one pass over the canonical delta list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffSummary {
    /// Number of loci that differ (equal to the delta count).
    pub changed_loci: usize,
    /// Total loci compared (genome length).
    pub total_loci: usize,
    /// Sum of |after - before| over scalar deltas.
    pub l1: f64,
    /// Max |after - before| over scalar deltas.
    pub linf: f64,
    /// Delta count per kind.
    pub by_kind: BTreeMap<DeltaKind, usize>,
}

/// The complete structural diff between two genomes of one family and schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenomeDiff {
    /// Brain family both genomes belong to.
    pub family: BrainFamilyId,
    /// Genome schema version both envelopes share.
    pub schema_version: u32,
    /// Typed deltas in canonical locus order.
    pub deltas: Vec<GenomeDelta>,
    /// Aggregate statistics over `deltas`.
    pub summary: DiffSummary,
}

/// A single point sample along a lineage trace for a specific locus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocusSample {
    /// Lineage generation.
    pub generation: u32,
    /// Stable Agent UID.
    pub agent_uid: AgentUid,
    /// Tick when the sample was recorded.
    pub tick: Tick,
    /// Value at this locus, or `None` if the locus is absent in an older schema/shape.
    pub value: Option<LocusValue>,
}

/// Trace a specific locus value across a sequence of lineage ancestor envelopes.
#[must_use]
pub fn trace_lineage_locus(
    codec: &dyn BrainFamilyCodec,
    lineage_samples: &[(u32, AgentUid, Tick, BrainGenomeEnvelope)],
    locus: Locus,
) -> Vec<LocusSample> {
    lineage_samples
        .iter()
        .map(|(generation, agent_uid, tick, envelope)| {
            let value = codec.genome_loci(envelope).ok().and_then(|loci| {
                loci.into_iter()
                    .find(|(loc, _)| *loc == locus)
                    .map(|(_, val)| val)
            });
            LocusSample {
                generation: *generation,
                agent_uid: *agent_uid,
                tick: *tick,
                value,
            }
        })
        .collect()
}

/// Export a locus trace as a CSV string.
#[must_use]
pub fn export_locus_trace_csv(samples: &[LocusSample], locus: Locus) -> String {
    let mut out = String::new();
    // Formatting into a String is infallible.
    let _ = writeln!(out, "# Locus Trace: {}", locus.human());
    out.push_str("generation,agent_uid,tick,value_type,value\n");
    for s in samples {
        match s.value {
            Some(LocusValue::Scalar(v)) => {
                let _ = writeln!(
                    out,
                    "{},{},{},scalar,{v}",
                    s.generation, s.agent_uid.0, s.tick.0
                );
            }
            Some(LocusValue::Scalar64(v)) => {
                let _ = writeln!(
                    out,
                    "{},{},{},scalar64,{v}",
                    s.generation, s.agent_uid.0, s.tick.0
                );
            }
            Some(LocusValue::Target(v)) => {
                let _ = writeln!(
                    out,
                    "{},{},{},target,{v}",
                    s.generation, s.agent_uid.0, s.tick.0
                );
            }
            Some(LocusValue::Kind(v)) => {
                let _ = writeln!(
                    out,
                    "{},{},{},kind,{v}",
                    s.generation, s.agent_uid.0, s.tick.0
                );
            }
            None => {
                let _ = writeln!(
                    out,
                    "{},{},{},gap,GAP",
                    s.generation, s.agent_uid.0, s.tick.0
                );
            }
        }
    }
    out
}

struct LocusTracePoint {
    x: f64,
    y: Option<f64>,
    gap: bool,
}

fn finite_trace_scalar(sample: &LocusSample) -> Option<f64> {
    sample.value?.scalar().filter(|value| value.is_finite())
}

/// Scale the horizontal axis over the whole lineage and the vertical axis over
/// finite scalar observations. Keep a point for each sample so a gap breaks the line.
#[expect(
    clippy::suboptimal_flops,
    reason = "chart projection preserves separate arithmetic rounding between exporters"
)]
fn locus_trace_points(samples: &[LocusSample]) -> Vec<LocusTracePoint> {
    let mut min_generation = u32::MAX;
    let mut max_generation = u32::MIN;
    let mut min_value = f64::INFINITY;
    let mut max_value = f64::NEG_INFINITY;
    for sample in samples {
        min_generation = min_generation.min(sample.generation);
        max_generation = max_generation.max(sample.generation);
        if let Some(value) = finite_trace_scalar(sample) {
            min_value = min_value.min(value);
            max_value = max_value.max(value);
        }
    }
    let generation_span = f64::from(max_generation.saturating_sub(min_generation)).max(1.0);
    samples
        .iter()
        .map(|sample| LocusTracePoint {
            x: f64::from(TRACE_PADDING)
                + f64::from(sample.generation - min_generation) / generation_span
                    * f64::from(TRACE_WIDTH - 2 * TRACE_PADDING),
            y: finite_trace_scalar(sample).map(|value| {
                f64::from(TRACE_HEIGHT - TRACE_PADDING)
                    - trace_fraction(value, min_value, max_value)
                        * f64::from(TRACE_HEIGHT - 2 * TRACE_PADDING)
            }),
            gap: sample.value.is_none_or(|value| !value.is_finite()),
        })
        .collect()
}

/// Export a locus trace as an SVG chart string.
#[must_use]
pub fn export_locus_trace_svg(samples: &[LocusSample], locus: Locus) -> String {
    let width = f64::from(TRACE_WIDTH);
    let height = f64::from(TRACE_HEIGHT);

    let mut svg = String::new();
    let _ = write!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">"#
    );
    svg.push_str(r##"<rect width="100%" height="100%" fill="#1e1e2e"/>"##);
    let _ = write!(
        svg,
        r##"<text x="{}" y="25" fill="#cdd6f4" font-size="14" font-family="sans-serif" text-anchor="middle">Locus Trace: {}</text>"##,
        width / 2.0,
        locus.human()
    );

    let points = locus_trace_points(samples);
    for segment in points.split(|point| point.y.is_none()) {
        let mut coordinates = segment
            .iter()
            .filter_map(|point| point.y.map(|y| (point.x, y)));
        let Some((x, y)) = coordinates.next() else {
            continue;
        };
        if segment.len() == 1 {
            let _ = write!(
                svg,
                r##"<circle cx="{x:.1}" cy="{y:.1}" r="3" fill="#cdd6f4"/>"##
            );
            continue;
        }
        let _ = write!(
            svg,
            r##"<polyline fill="none" stroke="#89b4fa" stroke-width="2" points="{x:.1},{y:.1}"##
        );
        for (x, y) in coordinates {
            let _ = write!(svg, " {x:.1},{y:.1}");
        }
        svg.push_str("\"/>");
    }
    let gap_top = f64::from(TRACE_HEIGHT - TRACE_PADDING) - 4.0;
    for point in points.iter().filter(|point| point.gap) {
        let left = point.x - 4.0;
        let _ = write!(
            svg,
            r##"<path d="M {left:.1} {gap_top:.1} l 8 8 m -8 0 l 8 -8" fill="none" stroke="#f38ba8"/>"##
        );
    }

    svg.push_str("</svg>");
    svg
}

/// Normalize before narrowing to pixel coordinates, retaining sub-f32 differences and
/// avoiding overflow when finite endpoints straddle the full f64 range.
fn trace_fraction(value: f64, min: f64, max: f64) -> f64 {
    if min >= max {
        return 0.0;
    }
    let span = max - min;
    if span.is_finite() {
        (value - min) / span
    } else {
        let value_half = value * 0.5;
        let min_half = min * 0.5;
        let max_half = max * 0.5;
        (value_half - min_half) / (max_half - min_half)
    }
}

fn crc32_chunk(chunk_type: [u8; 4], data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).expect("PNG chunk length fits u32");
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_chunk(chunk_type, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    // 1. Signature
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

    // 2. IHDR Chunk
    let mut ihdr_data = Vec::with_capacity(13);
    ihdr_data.extend_from_slice(&width.to_be_bytes());
    ihdr_data.extend_from_slice(&height.to_be_bytes());
    ihdr_data.push(8); // 8-bit depth
    ihdr_data.push(6); // RGBA color type
    ihdr_data.push(0); // compression method 0
    ihdr_data.push(0); // filter method 0
    ihdr_data.push(0); // interlace method 0
    write_png_chunk(&mut out, *b"IHDR", &ihdr_data);

    // 3. IDAT Chunk
    let scanline_len = 1 + (width as usize) * 4;
    let mut raw_scanlines = Vec::with_capacity((height as usize) * scanline_len);
    for row in 0..(height as usize) {
        raw_scanlines.push(0); // Filter type 0: None
        let start = row * (width as usize) * 4;
        let end = start + (width as usize) * 4;
        raw_scanlines.extend_from_slice(&rgba[start..end]);
    }

    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&raw_scanlines, 6);
    write_png_chunk(&mut out, *b"IDAT", &compressed);

    // 4. IEND Chunk
    write_png_chunk(&mut out, *b"IEND", &[]);

    out
}

const TRACE_WIDTH: u16 = 600;
const TRACE_HEIGHT: u16 = 300;
const TRACE_PADDING: u16 = 40;

fn put_trace_pixel(pixels: &mut [u8], x: i32, y: i32, color: [u8; 4]) {
    let (Ok(x), Ok(y)) = (usize::try_from(x), usize::try_from(y)) else {
        return;
    };
    if x < usize::from(TRACE_WIDTH) && y < usize::from(TRACE_HEIGHT) {
        let idx = (y * usize::from(TRACE_WIDTH) + x) * 4;
        pixels[idx..idx + 4].copy_from_slice(&color);
    }
}

fn draw_trace_line(pixels: &mut [u8], mut x0: i32, mut y0: i32, x1: i32, y1: i32, color: [u8; 4]) {
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        put_trace_pixel(pixels, x0, y0, color);
        put_trace_pixel(pixels, x0 + 1, y0, color);
        put_trace_pixel(pixels, x0, y0 + 1, color);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

fn draw_trace_dot(pixels: &mut [u8], cx: i32, cy: i32, radius: i32, color: [u8; 4]) {
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= radius * radius {
                put_trace_pixel(pixels, cx + dx, cy + dy, color);
            }
        }
    }
}

fn draw_trace_cross(pixels: &mut [u8], cx: i32, cy: i32, size: i32, color: [u8; 4]) {
    for d in -size..=size {
        put_trace_pixel(pixels, cx + d, cy + d, color);
        put_trace_pixel(pixels, cx + d, cy - d, color);
    }
}

fn draw_trace_frame(pixels: &mut [u8]) {
    let axis_color = [69, 71, 90, 255]; // Catppuccin surface0
    draw_trace_line(
        pixels,
        i32::from(TRACE_PADDING),
        i32::from(TRACE_HEIGHT - TRACE_PADDING),
        i32::from(TRACE_WIDTH - TRACE_PADDING),
        i32::from(TRACE_HEIGHT - TRACE_PADDING),
        axis_color,
    );
    draw_trace_line(
        pixels,
        i32::from(TRACE_PADDING),
        i32::from(TRACE_PADDING),
        i32::from(TRACE_PADDING),
        i32::from(TRACE_HEIGHT - TRACE_PADDING),
        axis_color,
    );
    draw_trace_line(
        pixels,
        i32::from(TRACE_WIDTH - TRACE_PADDING),
        i32::from(TRACE_PADDING),
        i32::from(TRACE_WIDTH - TRACE_PADDING),
        i32::from(TRACE_HEIGHT - TRACE_PADDING),
        axis_color,
    );
    draw_trace_line(
        pixels,
        i32::from(TRACE_PADDING),
        i32::from(TRACE_PADDING),
        i32::from(TRACE_WIDTH - TRACE_PADDING),
        i32::from(TRACE_PADDING),
        axis_color,
    );
}

/// Export a locus trace as a headless PNG image buffer.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "chart coordinates are bounded by the fixed canvas before rounding to pixels"
)]
pub fn export_locus_trace_png(samples: &[LocusSample], _locus: Locus) -> Vec<u8> {
    let mut pixels =
        [30u8, 30u8, 46u8, 255u8].repeat(usize::from(TRACE_WIDTH) * usize::from(TRACE_HEIGHT));
    draw_trace_frame(&mut pixels);

    let points = locus_trace_points(samples);
    let line_color = [137, 180, 250, 255];
    let dot_color = [205, 214, 244, 255];
    let mut previous = None;
    for point in &points {
        let Some(y) = point.y else {
            previous = None;
            continue;
        };
        let x = point.x.round() as i32;
        let y = y.round() as i32;
        if let Some((px, py)) = previous {
            draw_trace_line(&mut pixels, px, py, x, y, line_color);
        }
        draw_trace_dot(&mut pixels, x, y, 3, dot_color);
        previous = Some((x, y));
    }
    for point in points.iter().filter(|point| point.gap) {
        draw_trace_cross(
            &mut pixels,
            point.x.round() as i32,
            i32::from(TRACE_HEIGHT - TRACE_PADDING),
            4,
            [243, 139, 168, 255],
        );
    }

    encode_rgba_png(u32::from(TRACE_WIDTH), u32::from(TRACE_HEIGHT), &pixels)
}

/// Degenerate inputs are typed, never a panic and never a silent empty diff.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GenomeDiffError {
    /// The two genomes belong to different brain families.
    #[error("cannot diff across brain families: {a} vs {b}")]
    FamilyMismatch {
        /// Family of the parent genome.
        a: BrainFamilyId,
        /// Family of the child genome.
        b: BrainFamilyId,
    },
    /// The two genomes use different schema versions.
    #[error("cannot diff across genome schemas: {a} vs {b}")]
    SchemaMismatch {
        /// Schema version of the parent genome.
        a: u32,
        /// Schema version of the child genome.
        b: u32,
    },
    /// The decoded locus lists differ in length.
    #[error("genome shape mismatch: {a_loci} loci vs {b_loci} loci")]
    ShapeMismatch {
        /// Locus count of the parent genome.
        a_loci: usize,
        /// Locus count of the child genome.
        b_loci: usize,
    },
    /// The decoded locus address sequences disagree at an index.
    #[error(
        "locus address mismatch at index {index}: parent has {parent_human} ({parent:?}) vs child has {child_human} ({child:?})"
    )]
    LocusMismatch {
        /// Index of the first mismatched locus address.
        index: usize,
        /// Parent locus address.
        parent: Locus,
        /// Child locus address.
        child: Locus,
        /// Human-readable parent locus description.
        parent_human: String,
        /// Human-readable child locus description.
        child_human: String,
    },
    /// The value kinds disagree at a shared locus address.
    #[error(
        "locus value type mismatch at index {index} ({locus:?}): parent is {parent_type} vs child is {child_type}"
    )]
    ValueTypeMismatch {
        /// Index of the locus with mismatched value kinds.
        index: usize,
        /// The locus address.
        locus: Locus,
        /// Parent value kind name.
        parent_type: &'static str,
        /// Child value kind name.
        child_type: &'static str,
    },
    /// A scalar or the aggregate scalar distance cannot be represented finitely.
    #[error("non-finite genome difference at index {index} ({locus:?})")]
    NumericalOverflow {
        /// Index of the first unrepresentable scalar difference.
        index: usize,
        /// The locus address.
        locus: Locus,
    },
    /// The family codec could not expose typed loci.
    #[error("family {family} cannot expose typed loci: {reason}")]
    Unsupported {
        /// Family that failed to decode.
        family: BrainFamilyId,
        /// Codec-reported failure detail.
        reason: String,
    },
}

const fn locus_value_type_name(val: LocusValue) -> &'static str {
    match val {
        LocusValue::Scalar(_) => "scalar",
        LocusValue::Target(_) => "target",
        LocusValue::Kind(_) => "kind",
        LocusValue::Scalar64(_) => "scalar64",
    }
}

fn validate_diff_envelopes(
    parent: &BrainGenomeEnvelope,
    child: &BrainGenomeEnvelope,
) -> Result<(), GenomeDiffError> {
    if parent.family_id() != child.family_id() {
        return Err(GenomeDiffError::FamilyMismatch {
            a: parent.family_id().clone(),
            b: child.family_id().clone(),
        });
    }
    if parent.schema_version() != child.schema_version() {
        return Err(GenomeDiffError::SchemaMismatch {
            a: parent.schema_version(),
            b: child.schema_version(),
        });
    }
    Ok(())
}

/// Compute the typed structural diff between two genomes of the same family and schema.
///
/// Decoded through the family codec's locus view. Deltas are emitted in canonical locus
/// order, so two invocations produce identical bytes on any platform at any thread count.
/// An empty delta list means "no mutations" — and nothing else.
pub fn diff_genomes(
    codec: &dyn BrainFamilyCodec,
    parent: &BrainGenomeEnvelope,
    child: &BrainGenomeEnvelope,
) -> Result<GenomeDiff, GenomeDiffError> {
    validate_diff_envelopes(parent, child)?;
    let family = parent.family_id().clone();
    let parent_loci = codec
        .genome_loci(parent)
        .map_err(|error| GenomeDiffError::Unsupported {
            family: family.clone(),
            reason: error.to_string(),
        })?;
    let child_loci = codec
        .genome_loci(child)
        .map_err(|error| GenomeDiffError::Unsupported {
            family: family.clone(),
            reason: error.to_string(),
        })?;
    diff_genome_loci(parent, child, &parent_loci, &child_loci)
}

/// Compare canonical loci already decoded from the named protocol envelopes.
///
/// Interactive callers can bound each producer before decoding and reuse the selected
/// genome's locus vector for both its page and its parent comparison. The address, shape,
/// value-kind and envelope checks are identical to [`diff_genomes`]; this function performs
/// no decoding, so callers must supply the exact unmodified codec results for each envelope.
#[expect(
    clippy::too_many_lines,
    reason = "one aligned comparison keeps bitwise value checks and typed error boundaries together"
)]
pub fn diff_genome_loci(
    parent: &BrainGenomeEnvelope,
    child: &BrainGenomeEnvelope,
    parent_loci: &[(Locus, LocusValue)],
    child_loci: &[(Locus, LocusValue)],
) -> Result<GenomeDiff, GenomeDiffError> {
    validate_diff_envelopes(parent, child)?;
    let family = parent.family_id().clone();
    let schema_version = parent.schema_version();
    if parent_loci.len() != child_loci.len() {
        return Err(GenomeDiffError::ShapeMismatch {
            a_loci: parent_loci.len(),
            b_loci: child_loci.len(),
        });
    }

    let mut deltas = Vec::new();
    let mut l1 = 0.0_f64;
    let mut linf = 0.0_f64;
    let mut by_kind: BTreeMap<DeltaKind, usize> = BTreeMap::new();
    for (index, ((locus, before), (child_locus, after))) in
        parent_loci.iter().zip(child_loci.iter()).enumerate()
    {
        if locus != child_locus {
            return Err(GenomeDiffError::LocusMismatch {
                index,
                parent: *locus,
                child: *child_locus,
                parent_human: locus.human(),
                child_human: child_locus.human(),
            });
        }
        if !before.is_finite() || !after.is_finite() {
            return Err(GenomeDiffError::NumericalOverflow {
                index,
                locus: *locus,
            });
        }
        match (before, after) {
            (LocusValue::Scalar(before), LocusValue::Scalar(after)) => {
                if before.to_bits() != after.to_bits() {
                    let magnitude = (f64::from(*after) - f64::from(*before)).abs();
                    l1 += magnitude;
                    linf = linf.max(magnitude);
                    *by_kind.entry(DeltaKind::Scalar).or_insert(0) += 1;
                    deltas.push(GenomeDelta::Scalar {
                        locus: *locus,
                        before: *before,
                        after: *after,
                    });
                }
            }
            (LocusValue::Target(before), LocusValue::Target(after)) => {
                if before != after {
                    *by_kind.entry(DeltaKind::Retarget).or_insert(0) += 1;
                    deltas.push(GenomeDelta::Retarget {
                        locus: *locus,
                        before: *before,
                        after: *after,
                    });
                }
            }
            (LocusValue::Kind(before), LocusValue::Kind(after)) => {
                if before != after {
                    *by_kind.entry(DeltaKind::KindFlip).or_insert(0) += 1;
                    deltas.push(GenomeDelta::KindFlip {
                        locus: *locus,
                        before: *before,
                        after: *after,
                    });
                }
            }
            (LocusValue::Scalar64(before), LocusValue::Scalar64(after)) => {
                if before.to_bits() != after.to_bits() {
                    let magnitude = (after - before).abs();
                    l1 += magnitude;
                    linf = linf.max(magnitude);
                    *by_kind.entry(DeltaKind::Scalar).or_insert(0) += 1;
                    deltas.push(GenomeDelta::Scalar64 {
                        locus: *locus,
                        before: *before,
                        after: *after,
                    });
                }
            }
            _ => {
                return Err(GenomeDiffError::ValueTypeMismatch {
                    index,
                    locus: *locus,
                    parent_type: locus_value_type_name(*before),
                    child_type: locus_value_type_name(*after),
                });
            }
        }
        if !l1.is_finite() {
            return Err(GenomeDiffError::NumericalOverflow {
                index,
                locus: *locus,
            });
        }
    }

    Ok(GenomeDiff {
        family,
        schema_version,
        summary: DiffSummary {
            changed_loci: deltas.len(),
            total_loci: parent_loci.len(),
            l1,
            linf,
            by_kind,
        },
        deltas,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predecoded_diff_preserves_addresses_bits_and_finite_extreme_summaries() {
        let family = BrainFamilyId::new("inspection-test").unwrap();
        let parent = BrainGenomeEnvelope::new(
            family.clone(),
            1,
            1,
            vec![0],
            crate::BrainProvenance::default(),
        )
        .unwrap();
        let child =
            BrainGenomeEnvelope::new(family, 1, 1, vec![1], crate::BrainProvenance::default())
                .unwrap();
        let parent_loci = [
            (Locus::NodeBias(0), LocusValue::Scalar(-f32::MAX)),
            (Locus::NodeBias(1), LocusValue::Scalar(-0.0)),
            (
                Locus::NodeTarget { node: 0, conn: 0 },
                LocusValue::Target(1),
            ),
        ];
        let child_loci = [
            (Locus::NodeBias(0), LocusValue::Scalar(f32::MAX)),
            (Locus::NodeBias(1), LocusValue::Scalar(0.0)),
            (
                Locus::NodeTarget { node: 0, conn: 0 },
                LocusValue::Target(2),
            ),
        ];
        let diff = diff_genome_loci(&parent, &child, &parent_loci, &child_loci).unwrap();
        assert_eq!(diff.summary.changed_loci, 3);
        assert_eq!(diff.summary.total_loci, 3);
        assert_eq!(
            diff.summary.l1.to_bits(),
            (f64::from(f32::MAX) * 2.0).to_bits()
        );
        assert_eq!(diff.summary.linf.to_bits(), diff.summary.l1.to_bits());
        assert!(serde_json::to_string(&diff).unwrap().contains("l1"));
        let GenomeDelta::Scalar { before, after, .. } = diff.deltas[1] else {
            panic!("signed-zero change must remain a scalar difference");
        };
        assert_eq!(before.to_bits(), (-0.0_f32).to_bits());
        assert_eq!(after.to_bits(), 0.0_f32.to_bits());
        let mut misaligned = child_loci;
        misaligned.swap(0, 1);
        assert!(matches!(
            diff_genome_loci(&parent, &child, &parent_loci, &misaligned),
            Err(GenomeDiffError::LocusMismatch { index: 0, .. })
        ));
    }

    #[test]
    fn f64_differences_refuse_nonfinite_values_and_distance_overflow() {
        let genome = BrainGenomeEnvelope::new(
            BrainFamilyId::new("inspection-test").unwrap(),
            1,
            1,
            vec![0],
            crate::BrainProvenance::default(),
        )
        .unwrap();
        let before = [
            (Locus::NodeBias(0), LocusValue::Scalar64(0.0)),
            (Locus::NodeBias(1), LocusValue::Scalar64(0.0)),
        ];
        let after = [
            (Locus::NodeBias(0), LocusValue::Scalar64(f64::MAX)),
            (Locus::NodeBias(1), LocusValue::Scalar64(f64::MAX)),
        ];
        assert!(matches!(
            diff_genome_loci(&genome, &genome, &before, &after),
            Err(GenomeDiffError::NumericalOverflow { index: 1, .. })
        ));
        let negative = [(Locus::NodeBias(0), LocusValue::Scalar64(-f64::MAX))];
        assert!(matches!(
            diff_genome_loci(&genome, &genome, &negative, &after[..1]),
            Err(GenomeDiffError::NumericalOverflow { index: 0, .. })
        ));
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let invalid = [(Locus::NodeBias(0), LocusValue::Scalar64(value))];
            assert!(matches!(
                diff_genome_loci(&genome, &genome, &invalid, &invalid),
                Err(GenomeDiffError::NumericalOverflow { index: 0, .. })
            ));
        }
        let narrow = [(Locus::NodeBias(0), LocusValue::Scalar(0.0))];
        assert!(matches!(
            diff_genome_loci(&genome, &genome, &narrow, &before[..1]),
            Err(GenomeDiffError::ValueTypeMismatch { index: 0, .. })
        ));
    }

    #[test]
    fn f64_trace_exports_retain_one_ulp_and_subnormal_changes() {
        let locus = Locus::NodeWeightWide {
            node: 325,
            conn: 299,
        };
        let samples: Vec<_> = [1.0, f64::from_bits(1.0_f64.to_bits() + 1)]
            .into_iter()
            .zip([1, 2])
            .map(|(value, generation)| LocusSample {
                generation,
                agent_uid: AgentUid(u64::from(generation)),
                tick: Tick(u64::from(generation)),
                value: Some(LocusValue::Scalar64(value)),
            })
            .collect();
        let csv = export_locus_trace_csv(&samples, locus);
        assert!(csv.contains("1,1,1,scalar64,1\n"));
        assert!(csv.contains("2,2,2,scalar64,1.0000000000000002\n"));
        let svg = export_locus_trace_svg(&samples, locus);
        assert!(svg.contains("40.0,260.0 560.0,40.0"));
        let mut constant = samples.clone();
        constant[1].value = constant[0].value;
        assert_ne!(
            export_locus_trace_png(&samples, locus),
            export_locus_trace_png(&constant, locus),
            "a one-ULP change must not be flattened by f32 conversion"
        );
        let mut extremes = samples;
        extremes[0].value = Some(LocusValue::Scalar64(-f64::MAX));
        extremes[1].value = Some(LocusValue::Scalar64(f64::MAX));
        let svg = export_locus_trace_svg(&extremes, locus);
        assert!(svg.contains("40.0,260.0 560.0,40.0"));
        assert!(!svg.contains("NaN"));
        extremes[0].value = Some(LocusValue::Scalar64(0.0));
        extremes[1].value = Some(LocusValue::Scalar64(f64::from_bits(1)));
        assert!(export_locus_trace_svg(&extremes, locus).contains("40.0,260.0 560.0,40.0"));
    }

    #[test]
    fn locus_human_strings_name_the_gene() {
        assert_eq!(Locus::NodeBias(47).human(), "node 47 bias");
        assert_eq!(
            Locus::NodeWeight { node: 47, conn: 2 }.human(),
            "node 47 weight 2"
        );
        assert_eq!(
            Locus::NodeKind { node: 130, conn: 1 }.human(),
            "node 130 conn 1 kind"
        );
        assert_eq!(
            Locus::NodeTarget { node: 3, conn: 0 }.human(),
            "node 3 conn 0 target"
        );
        assert_eq!(Locus::Cell(47).human(), "cell 47");
    }

    #[test]
    fn test_trace_lineage_locus_and_exporters() {
        let locus = Locus::NodeBias(0);
        let samples = vec![
            LocusSample {
                generation: 1,
                agent_uid: AgentUid(100),
                tick: Tick(10),
                value: Some(LocusValue::Scalar(0.5)),
            },
            LocusSample {
                generation: 2,
                agent_uid: AgentUid(101),
                tick: Tick(20),
                value: Some(LocusValue::Scalar(0.75)),
            },
            LocusSample {
                generation: 3,
                agent_uid: AgentUid(102),
                tick: Tick(30),
                value: None, // gap
            },
        ];

        let csv = export_locus_trace_csv(&samples, locus);
        assert!(csv.contains("generation,agent_uid,tick,value_type,value"));
        assert!(csv.contains("1,100,10,scalar,0.5"));
        assert!(csv.contains("3,102,30,gap,GAP"));

        let svg = export_locus_trace_svg(&samples, locus);
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Locus Trace: node 0 bias"));
        assert!(svg.contains("<polyline"));

        let png = export_locus_trace_png(&samples, locus);
        assert_eq!(
            &png[0..8],
            &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
        );
        assert!(png.len() > 100);
    }

    #[test]
    fn trace_charts_keep_edge_gaps_and_do_not_connect_missing_observations() {
        fn scanlines(samples: &[LocusSample], locus: Locus) -> Vec<u8> {
            let png = export_locus_trace_png(samples, locus);
            // The encoder writes a 13-byte IHDR followed by a single IDAT.
            let idat = &png[33..];
            assert_eq!(&idat[4..8], b"IDAT");
            let length = u32::from_be_bytes(idat[..4].try_into().unwrap()) as usize;
            miniz_oxide::inflate::decompress_to_vec_zlib(&idat[8..8 + length]).unwrap()
        }
        fn pixel(scanlines: &[u8], x: usize, y: usize) -> &[u8] {
            let offset = y * (1 + usize::from(TRACE_WIDTH) * 4) + 1 + x * 4;
            &scanlines[offset..offset + 4]
        }

        let locus = Locus::NodeBias(0);
        let samples: Vec<_> = (1_u32..=5)
            .zip([
                None,
                Some(LocusValue::Scalar(2.0)),
                None,
                Some(LocusValue::Scalar(4.0)),
                None,
            ])
            .map(|(generation, value)| LocusSample {
                generation,
                agent_uid: AgentUid(u64::from(generation)),
                tick: Tick(u64::from(generation)),
                value,
            })
            .collect();
        let rows = scanlines(&samples, locus);
        let svg = export_locus_trace_svg(&samples, locus);
        let gap = [243, 139, 168, 255];
        let sample = [205, 214, 244, 255];
        let background = [30, 30, 46, 255];
        assert_eq!(pixel(&rows, 170, 260), sample);
        assert_eq!(pixel(&rows, 430, 40), sample);
        assert_eq!(pixel(&rows, 300, 150), background);
        for x in [40, 300, 560] {
            assert_eq!(pixel(&rows, x, 260), gap, "missing generation at x={x}");
        }
        assert!(!svg.contains("<polyline"));
        assert!(svg.contains(r#"<circle cx="170.0" cy="260.0""#));
        assert!(svg.contains(r#"<circle cx="430.0" cy="40.0""#));
        assert_eq!(svg.matches(r##"stroke="#f38ba8""##).count(), 3);

        let all_missing = [samples[0].clone(), samples[4].clone()];
        let rows = scanlines(&all_missing, locus);
        assert_eq!(pixel(&rows, 40, 260), gap);
        assert_eq!(pixel(&rows, 560, 260), gap);
        assert!(!export_locus_trace_svg(&all_missing, locus).contains("<circle"));
    }
}
