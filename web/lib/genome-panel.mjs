// The selected creature's brain genome: the numbers its brain is built from, read a page at a
// time from the Wasm (inspectGenome) and checked by genome.js before anything is shown. A genome
// never changes after birth, so the panel reads only when it opens, the selection changes or the
// visitor turns a page; it never polls.
import { validateGenomeInspection } from "./genome.js";

const byId = (id) => document.getElementById(id);
const count = new Intl.NumberFormat();
const precise = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 4 });
const message = (error) => error?.message || String(error);

const FAMILIES = { "mlp-baseline": "MLP", "dwraon-baseline": "DWRAON", assembly: "Assembly" };
const UNAVAILABLE = {
  missing_agent: "This creature is no longer in the world.",
  unbound_brain: "This creature has no brain.",
  genome_unavailable: "This creature’s brain has no recorded genome.",
  unsupported: "This brain family cannot list its genes.",
  source_budget_exceeded: "This genome is too large to read here.",
  invalid_genome: "This genome could not be decoded.",
  page_out_of_range: "That page is past the end of the genome.",
};
const PARENT_UNAVAILABLE = {
  parent_unavailable: "has died, so its genome is gone and there is nothing to compare with",
  material_mismatch: "no longer has the genome recorded at this birth",
  family_mismatch: "runs a different brain family",
  schema_mismatch: "stores its genome in another format version",
};

// DWRAON keeps each node's AND/OR operator in the kind slot just past its four inputs
// (scriptbots-brain dwraon.rs locus schema); its other kind slots say whether an input is inverted.
const DWRAON_OPERATOR_SLOT = 4;

// Name a gene by its typed address. A connection's "target" in the core's labels is the node it
// reads from, so it is called the input's source here.
function gene(locus, family) {
  const [kind, index] = Object.entries(locus)[0];
  const names = { NodeBias: "bias", NodeDamping: "damping", NodeGain: "gain" };
  if (names[kind]) return "node " + index + " " + names[kind];
  if (kind === "Hyper") return "hyperparameter " + index;
  if (kind === "Cell") return "cell " + index;
  const input = "node " + index.node + " input " + index.conn;
  if (kind === "NodeWeight" || kind === "NodeWeightWide") return input + " weight";
  if (kind === "NodeTarget" || kind === "NodeTargetWide") return input + " source";
  if (family === "dwraon-baseline") {
    return index.conn === DWRAON_OPERATOR_SLOT ? "node " + index.node + " operator" : input + " inverted";
  }
  return input + " kind";
}

// Show a gene's value in words where it is a choice rather than a number.
function display(kind, raw, locus, family) {
  if (kind === "Target" || kind === "Retarget") return "node " + raw;
  if (kind === "Kind" || kind === "KindFlip") {
    if (family === "dwraon-baseline") {
      if (Object.values(locus)[0].conn === DWRAON_OPERATOR_SLOT) return ["AND", "OR"][raw] ?? "kind " + raw;
      return ["no", "yes"][raw] ?? "kind " + raw;
    }
    if (family === "mlp-baseline") return ["regular", "change-sensitive"][raw] ?? "kind " + raw;
    return "kind " + raw;
  }
  return Object.is(raw, -0) ? "−0" : precise.format(raw);
}

function row(cells) {
  const tr = document.createElement("tr");
  for (const [text, title, className] of cells) {
    const td = document.createElement("td");
    td.textContent = text;
    if (title) td.title = title;
    if (className) td.className = className;
    tr.append(td);
  }
  return tr;
}

function range(paging, rows) {
  return count.format(paging.offset + 1) + "–" + count.format(paging.offset + rows) + " of " + count.format(paging.total);
}

function plural(n, one, many) {
  return count.format(n) + " " + (n === 1 ? one : many);
}

function summary({ changed_loci: changed, total_loci: total, by_kind: kinds, l1, linf }) {
  const parts = [];
  if (kinds.Scalar) parts.push(plural(kinds.Scalar, "changed value", "changed values"));
  if (kinds.Retarget) parts.push(plural(kinds.Retarget, "rewired input", "rewired inputs"));
  if (kinds.KindFlip) parts.push(plural(kinds.KindFlip, "switched kind", "switched kinds"));
  const moved = !kinds.Scalar ? ""
    : kinds.Scalar === 1 ? " The value moved by " + precise.format(l1) + "."
      : " The values moved by " + precise.format(l1) + " in total, at most " + precise.format(linf) + " in one gene.";
  return count.format(changed) + " of " + count.format(total) + (changed === 1 ? " genes differs" : " genes differ")
    + (parts.length ? ": " + parts.join(", ") : "") + "." + moved;
}

export function genomePanel({ request }) {
  const details = byId("genome-details");
  const status = byId("genome-status");
  const content = byId("genome-content");
  const buttons = {
    locus: [byId("genome-locus-prev"), byId("genome-locus-next")],
    delta: [byId("genome-delta-prev"), byId("genome-delta-next")],
  };
  let latest = null;
  let uid = null;
  let worldId = null;
  let page = { locus: 0, delta: 0 };
  let digest = null;
  let shown = null;
  let reading = 0;
  let pending = false;

  function clear(text) {
    shown = null;
    content.hidden = true;
    status.textContent = text;
    status.title = "";
    for (const id of ["genome-loci", "genome-deltas"]) byId(id).replaceChildren();
  }

  function idle() {
    for (const [kind, [previous, next]] of Object.entries(buttons)) {
      const paging = kind === "locus" ? shown?.paging : shown?.parentDiff.paging;
      previous.disabled = pending || !paging || paging.offset === 0;
      next.disabled = pending || !paging || !paging.hasMore;
    }
  }

  function render(detail) {
    if (detail.status !== "ready") {
      clear(UNAVAILABLE[detail.reason] ?? "This genome cannot be read.");
      return;
    }
    shown = detail;
    const family = FAMILIES[detail.familyId] ?? detail.familyId;
    status.textContent = family + " brain · generation " + count.format(detail.generation) + " · "
      + count.format(detail.paging.total) + " genes";
    status.title = "Family " + detail.familyId + ", schema " + detail.schemaVersion + ", genome " + detail.genomeDigest;
    const { derivation, parentUids, createdAt } = detail.provenance;
    const parents = parentUids.filter((id) => id !== null);
    const how = {
      Founder: "A founder with no parents",
      Clone: "Copied unchanged from parent " + parents[0],
      MutationOnly: "Copied from parent " + parents[0] + " with mutations",
      Crossover: "Mixed from parents " + parents.join(" and "),
      CrossoverThenMutation: "Mixed from parents " + parents.join(" and ") + ", then mutated",
    }[derivation];
    byId("genome-provenance").textContent = how + ". Created at tick " + count.format(BigInt(createdAt)) + ".";
    const diff = detail.parentDiff;
    const changes = byId("genome-changes");
    changes.hidden = diff.status !== "ready" || diff.paging.total === 0;
    byId("genome-deltas").replaceChildren();
    if (diff.status === "founder") {
      byId("genome-parent").textContent = "A founder has no parent genome to compare with.";
    } else if (diff.status === "unavailable") {
      byId("genome-parent").textContent = "Compared with parent " + parents[0] + ": unavailable. That parent "
        + (PARENT_UNAVAILABLE[diff.reason] ?? "cannot be compared (" + diff.reason.replaceAll("_", " ") + ")") + ".";
    } else {
      byId("genome-parent").textContent = "Compared with parent " + diff.parentUid + ", " + summary(diff.summary)
        + (diff.primaryOnly ? " The second parent, " + parents[1] + ", also gave genes, so some differences come from mixing, not mutation." : "");
      byId("genome-delta-page").textContent = diff.paging.total ? range(diff.paging, diff.deltas.length) : "";
      for (const delta of diff.deltas) {
        const [kind, change] = Object.entries(delta)[0];
        const label = (raw) => display(kind, raw, change.locus, detail.familyId);
        byId("genome-deltas").append(row([[gene(change.locus, detail.familyId), null, "gene"],
          [label(change.before), String(change.before)], [label(change.after), String(change.after)]]));
      }
    }
    byId("genome-locus-page").textContent = range(detail.paging, detail.loci.length);
    const loci = byId("genome-loci");
    loci.replaceChildren();
    for (const locus of detail.loci) {
      const [kind, raw] = Object.entries(locus.value)[0];
      loci.append(row([[count.format(locus.index)], [gene(locus.locus, detail.familyId), locus.label, "gene"],
        [display(kind, raw, locus.locus, detail.familyId), String(raw)]]));
    }
    content.hidden = false;
  }

  async function read() {
    if (!details.open || uid === null || !latest || latest.world.id !== worldId) return;
    const mine = ++reading;
    const frame = latest;
    const subject = uid;
    const source = { uid: subject, sessionId: frame.identity.sessionId, epoch: frame.snapshot.epoch,
      identity: frame.identity, locusOffset: page.locus, deltaOffset: page.delta, genomeDigest: digest };
    pending = true;
    idle();
    if (!shown) status.textContent = "Reading the genome of creature " + subject + "…";
    try {
      const { value: detail } = await request("genome", { uid: subject, locusOffset: page.locus, deltaOffset: page.delta },
        [], frame.world.id);
      if (mine !== reading) return;
      const valid = validateGenomeInspection(detail, source);
      if (valid.status === "ready") digest = valid.genomeDigest;
      render(valid);
    } catch (error) {
      if (mine !== reading) return;
      clear("The genome could not be read. " + message(error));
    } finally {
      if (mine === reading) {
        pending = false;
        idle();
      }
    }
  }

  function turn(kind, direction) {
    const paging = kind === "locus" ? shown?.paging : shown?.parentDiff.paging;
    if (pending || !paging) return;
    const offset = paging.offset + direction * paging.limit;
    if (offset < 0 || offset >= paging.total) return;
    page = { ...page, [kind]: offset };
    void read();
  }

  for (const [kind, [previous, next]] of Object.entries(buttons)) {
    previous.addEventListener("click", () => turn(kind, -1));
    next.addEventListener("click", () => turn(kind, 1));
  }
  details.addEventListener("toggle", () => {
    if (details.open && !shown && !pending) void read();
  });
  idle();

  return {
    /** Remember the newest frame; a new world drops the selection's genome. */
    frame(frame) {
      latest = frame;
      if (uid !== null && frame.world.id !== worldId) this.select(null);
    },
    /** Show the genome of a newly selected creature, or none. */
    select(next) {
      const nextWorld = next === null ? null : latest?.world.id ?? null;
      if (next === uid && nextWorld === worldId) return;
      uid = next;
      worldId = nextWorld;
      page = { locus: 0, delta: 0 };
      digest = null;
      reading++;
      pending = false;
      clear(uid === null ? "Select a creature to read its brain genome." : "Open to read this creature’s brain genome.");
      idle();
      void read();
    },
  };
}
