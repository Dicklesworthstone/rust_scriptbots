import { ExperimentController } from "./experiments.js";
import { initializeExperimentArmEditor, initializeExperimentSweepEditor,
  initializeExperimentPlanEditor, initializeExperimentRecoveryControls,
  readExperimentForm, experimentFamilyMetrics, renderExperimentLab,
  experimentObservationExport } from "./experiment-view.js";

const errorText = (error) => String(error?.message || error || "Unknown experiment failure").slice(0, 1024);

/** Fresh matched-seed cohorts share the explicitly connected native host, never a local owner. */
export function nativeExperiments({ sourceClient }) {
  const byId = (name) => document.getElementById("experiment-" + name);
  const panel = byId("lab");
  const form = document.getElementById("native-experiment-form");
  const formError = byId("form-error");
  const downloadStatus = byId("download-status");
  const exportStatus = byId("export-status");
  let visible = false;
  let connected = false;
  let downloadUrl = null;
  let pendingDownload = null;

  const controller = new ExperimentController({
    tabStorage: () => window.sessionStorage,
    list: (request, signal) => sourceClient(request).listExperiments({ ...request, signal }),
    create: (request, signal) => sourceClient(request).createExperiment(request, { signal }),
    status: (request, signal) => sourceClient(request).experimentStatus(request.experimentId,
      { sessionId: request.sessionId, signal }),
    cancel: (request, signal) => sourceClient(request).cancelExperiment(request.experimentId,
      { sessionId: request.sessionId, signal }),
    resume: (request, signal) => sourceClient(request).resumeExperiment(request.experimentId,
      { sessionId: request.sessionId, signal }),
    retryFailed: (request, signal) => sourceClient(request).retryFailedExperiment(request.experimentId,
      { sessionId: request.sessionId, expectedGeneration: request.expectedGeneration, signal }),
    compare: (request, signal) => sourceClient(request).compareExperiment(request.experimentId,
      { ...request, signal }),
    compareFamily: (request, signal) => sourceClient(request).compareExperimentFamily(request.experimentId,
      { ...request, signal }),
    artifacts: (request, signal) => sourceClient(request).experimentRunArtifacts(request.experimentId,
      request.runId, { sessionId: request.sessionId, signal }),
    download: (request, signal) => sourceClient(request).downloadArtifact(request.artifactId,
      { sessionId: request.sessionId, expected: request.expected, maxBytes: request.maxBytes, signal }),
    onChange: () => renderExperimentLab(panel, controller),
  });

  function isVisible() { return visible && panel.open && !document.hidden; }

  function revokeDownload() {
    if (downloadUrl !== null) URL.revokeObjectURL(downloadUrl);
    downloadUrl = null;
  }

  function offerDownload(result) {
    if (!isVisible()) throw new Error("Open the matched-seed experiment panel to save this file.");
    if (!(result?.blob instanceof Blob) || typeof result.filename !== "string" || !result.filename) {
      throw new Error("The experiment did not return a downloadable file.");
    }
    revokeDownload();
    downloadUrl = URL.createObjectURL(result.blob);
    const link = document.createElement("a");
    link.href = downloadUrl;
    link.download = result.filename;
    document.body.append(link);
    link.click();
    link.remove();
  }

  initializeExperimentArmEditor(form);
  initializeExperimentSweepEditor(form);
  const planEditor = initializeExperimentPlanEditor(form, { saveDownload: offerDownload });
  initializeExperimentRecoveryControls(panel, controller);

  function updateEnabled() {
    const shown = isVisible();
    controller.setEnabled(shown && connected && controller.source !== null);
    if (!shown) planEditor.cancelRead();
    if (!controller.enabled && pendingDownload !== null) {
      pendingDownload = null;
      downloadStatus.textContent = "Run download cancelled because the native source or experiment panel is inactive. Select the file or bundle again to retry.";
    }
  }

  async function action(operation, local = false) {
    if (!isVisible() || (!local && !controller.canOperate)) return;
    const source = controller.source, generation = controller.generation;
    try {
      formError.textContent = "";
      await operation();
    } catch (error) {
      if (controller.source === source && controller.generation === generation && isVisible()) {
        formError.textContent = errorText(error);
      }
    }
  }

  function bind(name, operation, local = false) {
    const button = byId(name);
    button.addEventListener("click", () => {
      if (!button.disabled) void action(operation, local);
    });
  }

  async function download(operation) {
    if (!isVisible() || !controller.canOperate) return;
    const pending = { source: controller.source, generation: controller.generation };
    pendingDownload = pending;
    downloadStatus.textContent = "Reading and verifying the selected completed run's files…";
    const current = () => pendingDownload === pending && controller.source === pending.source
      && controller.generation === pending.generation && controller.enabled && isVisible();
    try {
      const result = await operation();
      if (!current()) return;
      if (!result) {
        downloadStatus.textContent = "Run download unavailable. " + (controller.notice || "No verified file was returned.");
        return;
      }
      offerDownload(result);
      downloadStatus.textContent = result.filename + " is ready to save after verification. Your browser manages the final file save.";
    } catch (error) {
      if (current()) downloadStatus.textContent = "Run download unavailable: " + errorText(error);
    } finally {
      if (pendingDownload === pending) pendingDownload = null;
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!isVisible() || byId("launch").disabled || !controller.canLaunch || !form.reportValidity()) return;
    void action(() => controller.launch(readExperimentForm(form)));
  });
  for (const [name, operation] of [
    ["catalog-refresh", () => controller.refreshCatalog(true)],
    ["catalog-first", () => controller.firstPage()],
    ["catalog-next", () => controller.nextPage()],
    ["retry", () => controller.retryLaunch()],
    ["refresh", () => controller.refreshStatus(true)],
    ["cancel", () => controller.cancel()],
    ["resume", () => controller.resume()],
    ["retry-failed", () => controller.retryFailed()],
    ["artifacts-load", () => controller.loadRunArtifacts()],
    ["artifact-download", () => download(() => controller.downloadSelectedArtifact())],
    ["bundle-download", () => download(() => controller.downloadRunBundle())],
    ["compare", () => controller.compare({ baselineVariant: byId("compare-baseline").value,
      challengerVariant: byId("compare-challenger").value, metric: byId("metric").value })],
    ["compare-family", () => controller.compareFamily({ baselineVariant: byId("family-baseline").value,
      metrics: experimentFamilyMetrics(panel) })],
  ]) bind(name, operation);
  bind("run-previous", () => controller.previousRuns(), true);
  bind("run-next", () => controller.nextRuns(), true);
  bind("forget", () => {
    if (window.confirm("Forget this experiment's original retry reference? It may already have been admitted. This does not cancel server work; inspect the host's experiment catalog before creating another request.")) {
      controller.forgetLaunch();
    }
  });

  for (const [name, select] of [
    ["select", (value) => controller.open(value)],
    ["artifact-run", (value) => controller.selectArtifactRun(value)],
    ["artifact-select", (value) => controller.selectArtifact(value)],
  ]) {
    const input = byId(name);
    input.addEventListener("change", () => {
      if (!input.disabled && input.value) void action(() => select(input.value));
    });
  }
  for (const name of ["compare-baseline", "compare-challenger", "metric"]) {
    byId(name).addEventListener("change", () => { if (isVisible()) controller.clearComparison(); });
  }
  for (const name of ["family-baseline", "family-metrics"]) {
    byId(name).addEventListener("change", () => {
      if (isVisible()) renderExperimentLab(panel, controller);
    });
  }
  byId("export").addEventListener("click", () => {
    if (byId("export").disabled || !isVisible()) return;
    try {
      offerDownload(experimentObservationExport(controller));
      exportStatus.textContent = "Browser observation JSON is ready to save. It retains the observed status and comparison reports; verified server run bundles are separate downloads.";
    } catch (error) {
      exportStatus.textContent = "Observation export unavailable: " + errorText(error);
    }
  });
  panel.addEventListener("toggle", updateEnabled);
  document.addEventListener("visibilitychange", updateEnabled);
  renderExperimentLab(panel, controller);

  return {
    observe(frame, token) {
      if (controller.source && (controller.source.sessionId !== frame.identity.sessionId || controller.source.token !== token)) {
        planEditor.cancelRead();
        pendingDownload = null;
        revokeDownload();
        downloadStatus.textContent = "";
        exportStatus.textContent = "";
        formError.textContent = "";
      }
      controller.observe(frame, token);
      updateEnabled();
    },
    enable(value, available) {
      visible = Boolean(value);
      connected = Boolean(available);
      updateEnabled();
    },
    poll() { if (controller.enabled) controller.poll(); },
    reset(message = "Connect to a native host to browse or submit matched-seed experiments.") {
      connected = false;
      controller.reset(message);
      planEditor.cancelRead();
      pendingDownload = null;
      revokeDownload();
      downloadStatus.textContent = "";
      exportStatus.textContent = "";
      formError.textContent = "";
    },
  };
}
