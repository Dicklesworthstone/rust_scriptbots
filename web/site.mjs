const plate = document.getElementById("plate-image");
const viewName = document.getElementById("plate-view");
const plateNote = document.getElementById("plate-note");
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
