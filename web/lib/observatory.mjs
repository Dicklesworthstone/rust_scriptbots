const count = new Intl.NumberFormat();
const compact = new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 0 });
const decimal = new Intl.NumberFormat(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const pct = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 0 });
const generations = ["0", "1", "2–3", "4–7", "8+"];
const colors = ["#7ce4a0", "#7edcd8", "#bcdf90", "#f2c483", "#d8afe7"];
const byId = (id) => document.getElementById(id);
const measure = (value) => value == null ? "—" : decimal.format(value);
const range = (first, last) => first === last ? count.format(first) : count.format(first) + "–" + count.format(last);

function makeTiles(root, length) {
  return Array.from({ length }, (_, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.index = index;
    root.append(button);
    return button;
  });
}

function showRows(list, rows) {
  for (const [index, [message, uid]] of rows.entries()) {
    let item = list.children[index];
    if (!item) {
      item = document.createElement("li");
      const label = document.createElement("span");
      const button = document.createElement("button");
      button.type = "button";
      item.append(label, button);
      list.append(item);
    }
    item.firstChild.textContent = message;
    const button = item.lastChild;
    button.dataset.uid = uid ?? "";
    button.hidden = uid == null;
    if (uid != null) button.textContent = "Follow " + uid;
  }
  while (list.children.length > rows.length) list.lastChild.remove();
}

export function observatory({ follow, visit }) {
  const plot = byId("trend");
  const cursor = byId("trend-cursor");
  const atlas = byId("atlas-cells");
  const condition = byId("condition-cells");
  const generationBar = byId("generations");
  const generationLegend = byId("generation-legend");
  const founders = byId("lineages");
  const signals = byId("anomaly-signals");
  let report;
  let pinnedTick = null;
  let region = null;
  let layer = "population";
  let atlasTiles = [];
  let conditionTiles = [];

  function drawTrend() {
    if (!report) return;
    const points = report.trend;
    const selected = pinnedTick == null ? -1
      : points.findIndex((point) => point.first_tick <= pinnedTick && point.last_tick >= pinnedTick);
    if (selected === -1) pinnedTick = null;
    const at = selected === -1 ? points.length - 1 : selected;
    const sample = points[at];
    plot.parentElement.hidden = cursor.hidden = !sample;
    cursor.disabled = points.length < 2;
    cursor.max = Math.max(0, points.length - 1);
    cursor.value = Math.max(0, at);
    byId("trend-latest").disabled = pinnedTick == null;
    const reading = sample ? "Ticks " + range(sample.first_tick, sample.last_tick)
      + " · " + count.format(sample.population) + " living · "
      + count.format(sample.births) + " born · " + count.format(sample.deaths) + " died"
      + (sample.other_population_change == null ? "" : " · "
        + (sample.other_population_change > 0 ? "+" : "")
        + count.format(sample.other_population_change) + " other change")
      : "Run the world to collect completed ticks.";
    byId("trend-reading").textContent = reading;
    cursor.setAttribute("aria-valuetext", reading);

    if (!sample) return;
    const width = plot.clientWidth;
    const height = plot.clientHeight;
    if (!width || !height) return;
    const scale = Math.min(1.5, devicePixelRatio);
    const pixels = [Math.round(width * scale), Math.round(height * scale)];
    if (plot.width !== pixels[0] || plot.height !== pixels[1]) [plot.width, plot.height] = pixels;
    const context = plot.getContext("2d");
    context.setTransform(scale, 0, 0, scale, 0, 0);
    context.clearRect(0, 0, width, height);
    const left = 37;
    const right = width - 8;
    const top = 12;
    const bottom = height * .65;
    const turnover = height - 18;
    const peak = Math.max(1, ...points.map((point) => Number(point.peak_population)));
    const maxTurnover = Math.max(0, ...points.map((point) => Math.max(Number(point.births), Number(point.deaths))));
    const step = (right - left) / Math.max(1, points.length);
    const x = (index) => left + (index + .5) * step;
    const y = (population) => bottom - (bottom - top) * Number(population) / peak;
    context.font = "10px ui-monospace, monospace";
    context.textBaseline = "middle";
    context.fillStyle = "#a7beb3";
    context.strokeStyle = "#344e40";
    context.beginPath();
    for (const height of [top, (top + bottom) / 2, bottom, turnover]) {
      context.moveTo(left, height);
      context.lineTo(right, height);
    }
    context.stroke();
    context.fillText(compact.format(peak), 0, top);
    context.fillText("0", 0, bottom);
    if (maxTurnover) context.fillText(compact.format(maxTurnover), 0, bottom + 12);
    const shadow = context.createLinearGradient(0, top, 0, bottom);
    shadow.addColorStop(0, "#72e5a149");
    shadow.addColorStop(1, "#72e5a103");
    context.fillStyle = shadow;
    context.beginPath();
    context.moveTo(x(0), bottom);
    points.forEach((point, index) => context.lineTo(x(index), y(point.population)));
    context.lineTo(x(points.length - 1), bottom);
    context.closePath();
    context.fill();
    context.strokeStyle = colors[0];
    context.lineWidth = 2;
    context.beginPath();
    points.forEach((point, index) => {
      if (index === 0) context.moveTo(x(index), y(point.population));
      else context.lineTo(x(index), y(point.population));
    });
    context.stroke();
    const bar = Math.min(9, step * .34);
    const span = turnover - bottom - 11;
    points.forEach((point, index) => {
      context.fillStyle = colors[1];
      const births = Number(point.births) / Math.max(1, maxTurnover) * span;
      context.fillRect(x(index) - bar, turnover - births, bar, births);
      context.fillStyle = "#f09b90";
      const deaths = Number(point.deaths) / Math.max(1, maxTurnover) * span;
      context.fillRect(x(index), turnover - deaths, bar, deaths);
    });
    context.strokeStyle = "#bad5c7";
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(x(at), top);
    context.lineTo(x(at), turnover);
    context.stroke();
    context.fillStyle = colors[0];
    context.beginPath();
    context.arc(x(at), y(sample.population), 3.5, 0, 2 * Math.PI);
    context.fill();
    context.fillStyle = "#a7beb3";
    context.fillText(count.format(points[0].first_tick), left, height - 5);
    context.textAlign = "right";
    context.fillText(count.format(points.at(-1).last_tick), right, height - 5);
    context.textAlign = "left";
  }

  function regionName(index) {
    const columns = Number(report.atlas.columns);
    const column = index % columns;
    const row = Math.floor(index / columns);
    return String.fromCharCode(65 + column) + (row + 1);
  }

  function showAtlas() {
    if (!report) return;
    const { regions } = report.atlas;
    if (atlasTiles.length !== regions.length) {
      atlas.replaceChildren();
      atlasTiles = makeTiles(atlas, regions.length);
    }
    const values = regions.map((region) => {
      if (layer === "stress") return region.paired ? Number(region.both_low) / Number(region.paired) : null;
      return region[layer] == null ? null : Number(region[layer]);
    });
    const maximum = Math.max(0, ...values);
    atlasTiles.forEach((tile, index) => {
      const value = values[index];
      tile.style.setProperty("--level", maximum > 0 && value != null ? 76 * value / maximum + "%" : "0%");
      tile.style.setProperty("--tile", layer === "stress" ? "#da9970" : layer === "speed" ? "#5aafc3" : "#65c58a");
      tile.setAttribute("aria-pressed", String(index === region));
      const label = layer === "stress" && value != null ? pct.format(value) : measure(value);
      tile.textContent = layer === "population" && value ? compact.format(value) : "";
      tile.title = regionName(index) + " · " + label + " " + layer;
      tile.setAttribute("aria-label", tile.title);
    });
    const picked = regions[region];
    byId("visit-region").disabled = !picked;
    byId("atlas-reading").textContent = !picked ? "Select a region to inspect it."
      : regionName(region) + " · " + count.format(picked.population) + " living · " + measure(picked.food)
        + " mean food · " + count.format(picked.both_low) + " of " + count.format(picked.paired)
        + " with low health and reserve · " + measure(picked.speed) + " speed";
  }

  function showCondition() {
    const conditionReport = report.analysis.condition;
    const { cells, totals, independent_count: expected } = conditionReport.all;
    const entries = [...cells].reverse().flat();
    if (conditionTiles.length !== entries.length) {
      condition.replaceChildren();
      conditionTiles = makeTiles(condition, entries.length);
    }
    const highest = Math.max(1, ...entries.map((cell) => Number(cell.count)));
    conditionTiles.forEach((tile, index) => {
      const cell = entries[index];
      const width = cells.length;
      const high = width - Math.floor(index / width);
      const reserve = index % width + 1;
      const threshold = 2 / width;
      tile.style.setProperty("--tile", high * threshold <= conditionReport.low_health_threshold
        && reserve * threshold <= conditionReport.low_reserve_threshold ? "#da9970" : "#60c6bf");
      tile.style.setProperty("--level", String(74 * Number(cell.count) / highest) + "%");
      tile.textContent = cell.count ? compact.format(cell.count) : "";
      tile.disabled = !cell.example;
      tile.dataset.uid = cell.example?.uid ?? "";
      tile.title = "Health up to " + measure(high * threshold) + ", reserve up to "
        + measure(reserve * threshold) + " · " + count.format(cell.count) + " creatures"
        + (cell.example ? " · Follow " + cell.example.uid : "");
      tile.setAttribute("aria-label", tile.title);
    });
    byId("condition-reading").textContent = count.format(totals.both_low) + " of "
      + count.format(totals.measured) + " below both cutoffs"
      + (expected == null ? "." : " · " + measure(expected) + " expected if independent.");
  }

  function showLineages() {
    generationBar.hidden = generationLegend.hidden = Number(report.population) === 0;
    if (!generationBar.children.length) {
      for (const color of colors) {
        const segment = document.createElement("span");
        const label = document.createElement("span");
        segment.style.setProperty("--key", color);
        label.style.setProperty("--key", color);
        generationBar.append(segment);
        generationLegend.append(label);
      }
    }
    report.generations.forEach((living, index) => {
      const segment = generationBar.children[index];
      const label = generationLegend.children[index];
      segment.hidden = label.hidden = Number(living) === 0;
      segment.style.flexGrow = String(living);
      label.textContent = "Gen " + generations[index] + " · " + count.format(living);
    });
    const rows = report.watch.founders.filter((founder) => founder.descendants > 0).map((founder) => [
      "Founder " + founder.uid + " · " + count.format(founder.descendants)
      + (Number(founder.descendants) === 1 ? " living descendant" : " living descendants"),
      founder.example.uid,
    ]);
    showRows(founders, rows.length ? rows : [["No descendant lineages observed in retained history.", null]]);
    const alerts = report.watch.signals.map((signal) => [
      (signal.metric === "energy" ? "Reserve" : "Health") + " · " + signal.status.replaceAll("_", " ")
      + " recent range · " + measure(signal.recent) + " vs " + measure(signal.reference_median)
      + " reference median",
      signal.drivers[0]?.creature.uid ?? null,
    ]);
    showRows(signals, alerts.length ? alerts : [["Collect more completed ticks to compare eight-tick blocks.", null]]);
  }

  function render(next) {
    report = next;
    byId("observatory-source").textContent = "Tick " + count.format(report.tick) + " · "
      + count.format(report.history_samples) + " completed ticks in view"
      + (report.missing_ticks > 0 ? " · " + count.format(report.missing_ticks) + " missing" : "");
    byId("obs-living").textContent = count.format(report.population);
    const reserves = report.analysis.reserves;
    byId("obs-reserve").textContent = reserves.count ? pct.format(Number(reserves.low) / Number(reserves.count)) : "—";
    byId("obs-reserve").title = count.format(reserves.low) + " of " + count.format(reserves.count)
      + " at or below " + measure(report.analysis.low_reserve_threshold);
    byId("obs-health").textContent = measure(report.mean_health);
    byId("obs-regions").textContent = measure(report.atlas.effective_regions);
    drawTrend();
    showAtlas();
    showCondition();
    showLineages();
  }

  cursor.addEventListener("input", () => {
    pinnedTick = report?.trend[Number(cursor.value)]?.last_tick ?? null;
    drawTrend();
  });
  byId("trend-latest").addEventListener("click", () => {
    pinnedTick = null;
    drawTrend();
  });
  document.querySelectorAll("[data-atlas]").forEach((button) => button.addEventListener("click", () => {
    layer = button.dataset.atlas;
    document.querySelectorAll("[data-atlas]").forEach((item) =>
      item.setAttribute("aria-pressed", String(item === button)));
    showAtlas();
  }));
  atlas.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-index]");
    if (!report || !button) return;
    region = Number(button.dataset.index);
    showAtlas();
  });
  byId("visit-region").addEventListener("click", () => {
    if (!report || region == null) return;
    const columns = Number(report.atlas.columns);
    const rows = Number(report.atlas.rows);
    const [width, height] = report.world_size;
    visit((region % columns + .5) * width / columns, (Math.floor(region / columns) + .5) * height / rows);
  });
  for (const list of [founders, signals, condition]) {
    list.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-uid]");
      if (button?.dataset.uid) follow(button.dataset.uid);
    });
  }
  new ResizeObserver(drawTrend).observe(plot);

  return {
    render,
    clear() {
      report = undefined;
      pinnedTick = region = null;
      atlas.replaceChildren();
      condition.replaceChildren();
      founders.replaceChildren();
      signals.replaceChildren();
      generationBar.hidden = generationLegend.hidden = true;
      atlasTiles = conditionTiles = [];
      byId("visit-region").disabled = byId("trend-latest").disabled = cursor.disabled = true;
      plot.parentElement.hidden = cursor.hidden = true;
      plot.getContext("2d").clearRect(0, 0, plot.width, plot.height);
      const source = byId("observatory-source");
      source.textContent = "Reading the live population…";
      delete source.dataset.tick;
      delete source.dataset.window;
      byId("trend-reading").textContent = "Run the world to collect completed ticks.";
      byId("atlas-reading").textContent = "Select a region to inspect it.";
      byId("condition-reading").textContent = "";
      for (const id of ["obs-living", "obs-reserve", "obs-health", "obs-regions"]) byId(id).textContent = "—";
    },
  };
}
