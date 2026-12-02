const byId = (id) => document.getElementById(id);
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

// The field guide's captures.
const plate = byId("plate-image");
const viewName = byId("plate-view");
const plateNote = byId("plate-note");
const lenses = [...document.querySelectorAll("[data-lens]")];
for (const button of lenses) {
  button.addEventListener("click", () => {
    lenses.forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
    plate.src = button.dataset.image;
    plate.alt = button.dataset.alt;
    plate.style.objectPosition = button.dataset.position;
    viewName.textContent = button.textContent;
    plateNote.textContent = button.dataset.note;
  });
}

// The header turns to glass once the page moves under it.
const root = document.documentElement;
let scrolled = null;
function markScroll() {
  const now = scrollY > 8;
  if (now !== scrolled) root.classList.toggle("scrolled", (scrolled = now));
}
addEventListener("scroll", markScroll, { passive: true });
markScroll();

// Each step of the guide opens its part of the live world above it.
const field = byId("field");
for (const button of document.querySelectorAll("[data-try]")) {
  button.addEventListener("click", () => {
    const step = button.dataset.try;
    const control = byId({ follow: "follow-oldest", observatory: "observatory-tab", lab: "lab-tab" }[step]);
    field.scrollIntoView({ behavior: reducedMotion.matches ? "auto" : "smooth", block: "center" });
    if (step === "follow" && !byId("world-tab").disabled) byId("world-tab").click();
    const ready = control && !control.disabled;
    if (ready) control.click();
    (ready && step !== "follow" ? control : field).focus({ preventScroll: true });
  });
}

// The chapter in view is the current one in the header.
const links = new Map([...document.querySelectorAll(".chapters a")].map((link) => [link.hash.slice(1), link]));
const chapters = [...links.keys()].map(byId).filter(Boolean);
if (chapters.length && "IntersectionObserver" in window) {
  const visible = new Set();
  const observer = new IntersectionObserver((entries) => {
    for (const { target, isIntersecting } of entries) visible[isIntersecting ? "add" : "delete"](target.id);
    const current = chapters.find(({ id }) => visible.has(id))?.id;
    for (const [id, link] of links) {
      if (id === current) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }
  }, { rootMargin: "-45% 0px -50% 0px" });
  chapters.forEach((chapter) => observer.observe(chapter));
}

// Measured charts: a crosshair and readout follow the pointer, or the arrow keys once a chart has focus.
// Each chart's numbers ride along in a JSON block; its table view holds the same values for everyone else.
const SVG = "http://www.w3.org/2000/svg";
const count = new Intl.NumberFormat("en-US");
for (const chart of document.querySelectorAll(".chart")) {
  const source = chart.querySelector(".chart-data");
  const svg = chart.querySelector("svg");
  const tip = chart.querySelector(".chart-tip");
  const hair = chart.querySelector(".xhair");
  if (!source || !svg || !tip || !hair) continue;
  const data = JSON.parse(source.textContent);
  const width = svg.viewBox.baseVal.width;
  const dots = data.pct ? [] : data.series.map(({ cls }) => {
    const dot = document.createElementNS(SVG, "circle");
    dot.setAttribute("class", "hover-dot " + cls);
    dot.setAttribute("r", "5");
    svg.append(dot);
    return dot;
  });
  let index = -1;
  const show = (next) => {
    index = Math.max(0, Math.min(data.xs.length - 1, next));
    const x = data.x0 + data.w * data.xs[index] / data.xmax;
    hair.setAttribute("x1", x);
    hair.setAttribute("x2", x);
    chart.classList.add("reading");
    dots.forEach((dot, k) => {
      dot.setAttribute("cx", x);
      dot.setAttribute("cy", data.y0 + data.h * (1 - data.series[k].v[index] / data.ymax));
    });
    const rows = [Object.assign(document.createElement("b"), { textContent: "Tick " + count.format(data.xs[index]) })];
    for (const series of data.series) {
      const row = document.createElement("span");
      const key = document.createElement("i");
      key.className = "key " + series.cls;
      const value = series.v[index];
      row.append(key, series.name + " ", Object.assign(document.createElement("strong"), {
        textContent: data.pct ? value + "% · " + count.format(series.n[index]) : count.format(value),
      }));
      rows.push(row);
    }
    tip.replaceChildren(...rows);
    tip.hidden = false;
    const box = svg.getBoundingClientRect();
    const px = x / width * box.width;
    const room = box.width - tip.offsetWidth;
    tip.style.left = Math.max(0, Math.min(room, px + (px + 16 + tip.offsetWidth > box.width ? -16 - tip.offsetWidth : 16))) + "px";
  };
  const hide = () => {
    tip.hidden = true;
    chart.classList.remove("reading");
  };
  const nearest = (clientX) => {
    const box = svg.getBoundingClientRect();
    const at = ((clientX - box.left) / box.width * width - data.x0) / data.w * data.xmax;
    let best = 0;
    data.xs.forEach((x, k) => { if (Math.abs(x - at) < Math.abs(data.xs[best] - at)) best = k; });
    return best;
  };
  svg.addEventListener("pointermove", (event) => show(nearest(event.clientX)));
  svg.addEventListener("pointerdown", (event) => show(nearest(event.clientX)));
  svg.addEventListener("pointerleave", (event) => { if (event.pointerType === "mouse") hide(); });
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", (event) => {
    const step = { ArrowRight: 1, ArrowLeft: -1, Home: -Infinity, End: Infinity }[event.key];
    if (step === undefined) {
      if (event.key === "Escape") hide();
      return;
    }
    event.preventDefault();
    show(index < 0 ? (step < 0 ? data.xs.length - 1 : 0) : Number.isFinite(step) ? index + step : step > 0 ? data.xs.length - 1 : 0);
  });
}

// Commands copy exactly as shown.
for (const button of document.querySelectorAll("[data-copy]")) {
  const code = byId(button.dataset.copy);
  if (!code || !navigator.clipboard) {
    button.hidden = true;
    continue;
  }
  let reset = 0;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(code.textContent.trim());
      button.textContent = "Copied";
      button.dataset.copied = "";
    } catch {
      button.textContent = "Select and copy";
    }
    clearTimeout(reset);
    reset = setTimeout(() => {
      button.textContent = "Copy";
      delete button.dataset.copied;
    }, 1800);
  });
}
