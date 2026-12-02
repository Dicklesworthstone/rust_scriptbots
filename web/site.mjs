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
