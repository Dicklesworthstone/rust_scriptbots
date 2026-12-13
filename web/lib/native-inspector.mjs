import { InspectionController, exactIdentity, pickAgent, renderInspector, renderInspectorSource,
  validateBrainInspection, renderBrainInspector, renderBrainSource } from "./inspector.js";
import { GenomeInspectionController, renderGenomeInspector, renderGenomeSource } from "./genome.js";
import { CanvasRenderer } from "./renderers/canvas.js";

const errorText = (error) => String(error?.message || error || "Unknown inspection failure").slice(0, 1024);

/** Read a selected native creature without borrowing or changing the local world's owner. */
export function nativeInspector({ getClient }) {
  const byId = (id) => document.getElementById(id);
  const field = (id) => byId("native-inspector-" + id);
  const brainField = (id) => byId("native-brain-" + id);
  const genomeField = (id) => byId("native-genome-" + id);
  const panel = byId("native-creature-inspector");
  const detailPanel = byId("native-agent-inspector");
  const brainPanel = byId("native-brain-inspector");
  const genomePanel = byId("native-genome-inspector");
  const world = field("world");
  let visible = false;
  let available = false;
  let frame = null;
  let sourceClient = null;
  let sourceEndpoint = null;
  let sourceGeneration = null;
  let canvas = null;
  let renderer = null;
  let paintedFrame = null;
  let paintedSelection = null;
  let previewError = null;

  const inspector = new InspectionController({
    enabled: false,
    read: (uid, request, signal) => clientFor(request).inspectAgent(uid,
      { sessionId: request.sessionId, epoch: request.epoch, signal }),
    onChange: paintDetail,
    onFrame: (state, observed) => renderInspectorSource(detailPanel, state, observed, "native-inspector-"),
  });
  const brain = new InspectionController({
    enabled: false,
    validate: validateBrainInspection,
    read: (uid, request, signal) => clientFor(request).inspectBrain(uid,
      { sessionId: request.sessionId, epoch: request.epoch, signal }),
    onChange: paintBrain,
    onFrame: (state, observed) => renderBrainSource(brainPanel, state, observed, "native-brain-"),
  });
  const genome = new GenomeInspectionController({
    read: (uid, request, signal) => clientFor(request).inspectGenome(uid,
      { sessionId: request.sessionId, epoch: request.epoch,
        locusOffset: request.locusOffset, deltaOffset: request.deltaOffset, signal }),
    onChange: paintGenome,
    onFrame: (state, observed) => renderGenomeSource(genomePanel, state, observed, "native-genome-"),
  });

  function isVisible() { return visible && panel.open && !document.hidden; }

  function canRead() {
    const client = getClient();
    return Boolean(isVisible() && available && frame && client === sourceClient
      && client?.state === "connected" && client.url === sourceEndpoint
      && client.tracker.sessionId === frame.identity.sessionId);
  }

  function clientFor(request) {
    if (!canRead() || request.sessionId !== frame.identity.sessionId
        || request.epoch !== frame.snapshot.epoch
        || request.context !== `${sourceGeneration}/${request.sessionId}/${request.epoch}`) {
      throw new Error("Wait for a verified live canvas from the selected creature's native owner before reading its detail.");
    }
    return sourceClient;
  }

  function syncButtons() {
    const active = canRead();
    field("uid").disabled = !active;
    field("select").disabled = !active;
    field("clear").disabled = !isVisible() || inspector.selectedUid === null;
    field("refresh").disabled = !active || !inspector.selectedUid || inspector.state.status === "missing";
    brainField("refresh").disabled = !active || !brain.enabled || !brain.selectedUid || brain.state.status === "missing";
    genomeField("refresh").disabled = !active || !genome.enabled || !genome.selectedUid
      || ["loading", "missing"].includes(genome.state.status);
    if (inspector.state.status === "inactive") {
      field("status").textContent = "Creature reads are stopped while this panel, page or native source is inactive.";
    }
  }

  function clearCanvas() {
    renderer?.destroy();
    renderer = null;
    canvas = null;
    paintedFrame = null;
    paintedSelection = null;
    world.replaceChildren();
  }

  function paintWorld() {
    const active = canRead();
    if (!active) {
      if (canvas) clearCanvas();
      previewError = null;
    } else if (paintedFrame !== frame || paintedSelection !== inspector.selectedUid) {
      previewError = null;
      try {
        if (!canvas) {
          canvas = document.createElement("canvas");
          canvas.setAttribute("role", "img");
          renderer = new CanvasRenderer(canvas);
          world.append(canvas);
        }
        const { width, height } = frame.snapshot.world;
        const scale = Math.min(640 / width, 360 / height);
        canvas.width = Math.max(1, Math.round(width * scale));
        canvas.height = Math.max(1, Math.round(height * scale));
        canvas.setAttribute("aria-label", "Select a native creature in the observed world at tick " + frame.identity.tick
          + ". Exact creature UID entry is also available below.");
        if (!renderer.render(frame.snapshot, { environment: frame.environment, identity: frame.identity,
          generation: sourceGeneration, selectedUid: inspector.selectedUid })) {
          throw new Error("The native world canvas could not be drawn.");
        }
        paintedFrame = frame;
        paintedSelection = inspector.selectedUid;
      } catch (error) {
        previewError = errorText(error);
        clearCanvas();
      }
    }
    const source = field("frame");
    source.dataset.state = active ? "current" : frame ? "last-observed" : "unavailable";
    source.dataset.preview = previewError ? "unavailable" : paintedFrame ? "rendered" : "inactive";
    for (const name of ["sessionId", "tick", "publicationRevision"]) {
      if (frame) source.dataset[name] = frame.identity[name];
      else delete source.dataset[name];
    }
    if (frame) source.dataset.epoch = frame.snapshot.epoch;
    else delete source.dataset.epoch;
    source.textContent = frame
      ? (active ? "Observed native world: " : "Last observed native world: ") + sourceEndpoint
        + "; owner " + frame.identity.sessionId + ", epoch " + frame.snapshot.epoch + ", tick " + frame.identity.tick
        + "; " + frame.snapshot.agents.length + " creatures in this publication."
        + (active ? " Select a creature here or enter its exact UID below." : " Reads require this source to be active.")
      : "Waiting for a verified live native canvas. Telemetry and saved observations do not supply creature inspection sources.";
    if (previewError) source.textContent += " Canvas preview unavailable: " + previewError
      + ". Enter a creature UID from this verified publication to inspect it.";
  }

  function paintDetail(state, observed) {
    renderInspector(detailPanel, state, observed, "native-inspector-");
    syncButtons();
    paintWorld();
  }

  function paintBrain(state, observed) {
    try { renderBrainInspector(brainPanel, state, observed, "native-brain-"); }
    catch (error) {
      renderBrainInspector(brainPanel, { status: "error", uid: state.uid, detail: null,
        message: "The brain observation could not be displayed: " + errorText(error) }, observed, "native-brain-");
    }
    syncButtons();
  }

  function paintGenome(state, observed) {
    renderGenomeInspector(genomePanel, state, observed, "native-genome-");
    syncButtons();
  }

  function updateEnabled() {
    const enabled = canRead();
    inspector.setEnabled(enabled);
    brain.setEnabled(enabled && brainPanel.open);
    genome.setEnabled(enabled && genomePanel.open);
    syncButtons();
    paintWorld();
  }

  function select(uid) {
    if (!canRead()) return;
    field("input-error").textContent = "";
    try {
      if (uid !== null) exactIdentity(uid);
      inspector.select(uid);
      brain.select(uid);
      genome.select(uid);
    } catch (error) { field("input-error").textContent = errorText(error); }
    paintWorld();
  }

  field("form").addEventListener("submit", (event) => {
    event.preventDefault();
    if (!field("select").disabled) select(field("uid").value.trim());
  });
  field("uid").addEventListener("input", () => { field("input-error").textContent = ""; });
  field("clear").addEventListener("click", () => {
    if (field("clear").disabled) return;
    inspector.clear();
    brain.clear();
    genome.clear();
    field("input-error").textContent = "";
    paintWorld();
  });
  field("refresh").addEventListener("click", () => {
    if (!field("refresh").disabled && canRead()) void inspector.refresh(true);
  });
  brainField("refresh").addEventListener("click", () => {
    if (!brainField("refresh").disabled && canRead()) void brain.refresh(true);
  });
  genomeField("refresh").addEventListener("click", () => {
    if (!genomeField("refresh").disabled && canRead()) void genome.restart();
  });
  for (const [id, kind, direction] of [["locus-prev", "locus", -1], ["locus-next", "locus", 1],
    ["delta-prev", "delta", -1], ["delta-next", "delta", 1]]) {
    genomeField(id).addEventListener("click", () => {
      if (!genomeField(id).disabled && canRead()) genome.navigate(kind, direction);
    });
  }
  world.addEventListener("click", (event) => {
    if (!canRead() || event.target !== canvas || paintedFrame !== frame) return;
    const rect = canvas.getBoundingClientRect();
    select(pickAgent(paintedFrame.snapshot, event.clientX - rect.left, event.clientY - rect.top,
      { width: rect.width, height: rect.height, canvasWidth: canvas.width, canvasHeight: canvas.height }));
  });
  for (const details of [panel, brainPanel, genomePanel]) details.addEventListener("toggle", updateEnabled);
  document.addEventListener("visibilitychange", updateEnabled);
  paintDetail(inspector.state, null);
  paintBrain(brain.state, null);
  paintGenome(genome.state, null);
  updateEnabled();

  return {
    enable(value, ready) {
      visible = Boolean(value);
      available = Boolean(ready);
      updateEnabled();
    },
    observe(remoteFrame, generation) {
      const client = getClient();
      if (remoteFrame.kind !== "canvas" || !client || client.state !== "connected"
          || client.tracker.sessionId !== remoteFrame.identity.sessionId) return;
      // Only the live stream's canonical canvas contains the evolution epoch.
      // File and historical review observations never enter this adapter.
      frame = { identity: remoteFrame.identity, snapshot: remoteFrame.payload,
        playback: remoteFrame.playback, environment: remoteFrame.environment };
      sourceClient = client;
      sourceEndpoint = client.url;
      sourceGeneration = `${generation}/${sourceEndpoint}`;
      for (const consumer of [inspector, brain, genome]) consumer.observe(frame, sourceGeneration);
      updateEnabled();
    },
    reset() {
      available = false;
      frame = null;
      sourceClient = null;
      sourceEndpoint = null;
      sourceGeneration = null;
      for (const consumer of [inspector, brain, genome]) { consumer.setEnabled(false); consumer.reset(); }
      field("input-error").textContent = "";
      updateEnabled();
    },
  };
}
