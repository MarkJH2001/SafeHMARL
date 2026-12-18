"use strict";

// Arrow-key navigation between inspection stages.
function bindTabs(tabs, select) {
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => select(tab));
    tab.addEventListener("keydown", event => {
      let next;
      if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
      if (event.key === "ArrowLeft") next = (index + tabs.length - 1) % tabs.length;
      if (event.key === "Home") next = 0;
      if (event.key === "End") next = tabs.length - 1;
      if (next !== undefined) {
        event.preventDefault();
        tabs[next].focus();
        select(tabs[next]);
      }
    });
  });
}

function initSceneCarousel() {
  const carousel = document.querySelector("#inspection-carousel");
  if (!carousel) return;
  const viewport = carousel.querySelector("#scene-viewport");
  const track = carousel.querySelector("#scene-track");
  const originals = [...track.children];
  const buttons = [...carousel.querySelectorAll("[data-scene]")];
  const caption = carousel.querySelector("#scene-caption");
  const status = carousel.querySelector("#scene-status");
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const labels = ["Initial allocation", "Concurrent inspection", "Feedback and reassignment", "Complete coverage"];
  const accepted = [0, 3, 5, 8];

  // End copies allow a continuous wrap in either direction.
  function copySlide(slide) {
    const copy = slide.cloneNode(true);
    copy.classList.remove("is-active");
    copy.setAttribute("aria-hidden", "true");
    return copy;
  }
  track.prepend(copySlide(originals.at(-1)));
  track.append(copySlide(originals[0]));
  const slides = [...track.children];
  slides.forEach(slide => { slide.querySelector("img").loading = "eager"; });
  let current = 0;
  let position = 1;
  let moving = false;
  let transitionTimer;

  function align(animate) {
    track.classList.toggle("is-instant", !animate || motion.matches);
    const slide = slides[position];
    const offset = (viewport.clientWidth - slide.offsetWidth) / 2 - slide.offsetLeft;
    track.style.transform = `translate3d(${offset}px, 0, 0)`;
    slides.forEach((item, index) => item.classList.toggle("is-active", index === position));
  }

  function update(announce) {
    buttons.forEach((button, index) => button.setAttribute("aria-pressed", String(index === current)));
    originals.forEach((slide, index) => slide.setAttribute("aria-hidden", String(index !== current)));
    caption.textContent = labels[current];
    if (announce) status.textContent = `${labels[current]}. ${accepted[current]} of 8 observations accepted.`;
  }

  function settle() {
    window.clearTimeout(transitionTimer);
    moving = false;
    position = current + 1;
    align(false);
    track.getBoundingClientRect();
  }

  function move(index, step = 0) {
    if (moving) settle();
    const next = (index + originals.length) % originals.length;
    if (next === current) return;
    current = next;
    position = step ? position + step : current + 1;
    moving = !motion.matches;
    align(true);
    update(true);
    // This timer only settles an initiated transition; it never changes stage.
    if (moving) transitionTimer = window.setTimeout(settle, 600);
    else settle();
  }

  bindTabs(buttons, button => move(buttons.indexOf(button)));
  carousel.querySelector("#scene-prev").addEventListener("click", () => move(current - 1, -1));
  carousel.querySelector("#scene-next").addEventListener("click", () => move(current + 1, 1));
  track.addEventListener("transitionend", event => {
    if (event.target === track && event.propertyName === "transform") settle();
  });

  let touchStart;
  viewport.addEventListener("pointerdown", event => {
    if (event.pointerType !== "mouse") touchStart = { x: event.clientX, y: event.clientY, id: event.pointerId };
  });
  viewport.addEventListener("pointerup", event => {
    if (!touchStart || event.pointerId !== touchStart.id) return;
    const dx = event.clientX - touchStart.x;
    const dy = event.clientY - touchStart.y;
    touchStart = null;
    if (Math.abs(dx) > 45 && Math.abs(dx) > Math.abs(dy) * 1.4) {
      const step = dx < 0 ? 1 : -1;
      move(current + step, step);
    }
  });
  viewport.addEventListener("pointercancel", () => { touchStart = null; });
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(settle).observe(viewport);
  else window.addEventListener("resize", settle);
  motion.addEventListener("change", settle);
  align(false);
  update(false);
}
initSceneCarousel();

const copyButton = document.querySelector("#copy-citation");
const copyStatus = document.querySelector("#copy-status");
copyButton.addEventListener("click", async () => {
  const code = document.querySelector("#bibtex");
  try {
    await navigator.clipboard.writeText(code.textContent.trim());
    copyButton.textContent = "Copied";
    copyStatus.textContent = "BibTeX copied to clipboard.";
    window.setTimeout(() => { copyButton.textContent = "Copy"; }, 1800);
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(code);
    selection.removeAllRanges();
    selection.addRange(range);
    copyStatus.textContent = "BibTeX selected. Copy using your keyboard.";
  }
});

// Keep the bottom row of the poster clear of native playback controls.
const overview = document.querySelector("#video video");
overview.classList.add("showing-poster");
overview.addEventListener("playing", () => overview.classList.remove("showing-poster"), { once: true });
