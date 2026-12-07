(() => {
  const removedSlides = new Set(["slide-2", "slide-6", "slide-7", "slide-10"]);
  document.querySelectorAll(".slide").forEach((slide) => {
    if (removedSlides.has(slide.id)) slide.remove();
  });
  const slides = [...document.querySelectorAll(".slide")];
  slides.forEach((slide, index) => {
    const number = String(index + 1).padStart(2, "0");
    const eyebrowNumber = slide.querySelector(".slide-head .eyebrow b");
    const chapter = slide.querySelector(".slide-head > span");
    if (eyebrowNumber) eyebrowNumber.textContent = number;
    if (chapter) chapter.innerHTML = chapter.innerHTML.replace(/^\s*\d{2}/, String(index).padStart(2, "0"));
  });
  const demoTitle = document.querySelector("#slide-9 .demo-title");
  if (demoTitle) {
    const transition = document.createElement("p");
    transition.className = "demo-transition";
    transition.textContent = "Now we move on to the demo.";
    demoTitle.insertAdjacentElement("afterend", transition);
  }
  let current = Math.max(0, slides.findIndex((slide) => `#${slide.id}` === location.hash));
  let touchStartX = null;

  function showSlide(index, updateHash = true) {
    current = Math.max(0, Math.min(slides.length - 1, index));
    slides.forEach((slide, i) => {
      const active = i === current;
      slide.classList.toggle("active", active);
      slide.setAttribute("aria-hidden", String(!active));
      if (active) slide.scrollTop = 0;
    });
    if (updateHash && location.hash !== `#${slides[current].id}`) {
      history.replaceState(null, "", `#${slides[current].id}`);
    }
  }

  function next() {
    if (current < slides.length - 1) {
      showSlide(current + 1);
    }
  }

  function previous() {
    if (current > 0) showSlide(current - 1);
  }

  document.addEventListener("keydown", (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    if (["ArrowRight", "PageDown", " "].includes(event.key)) {
      event.preventDefault();
      next();
    } else if (["ArrowLeft", "PageUp"].includes(event.key)) {
      event.preventDefault();
      previous();
    } else if (event.key.toLowerCase() === "f") {
      if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
      else document.exitFullscreen?.();
    }
  });

  document.addEventListener("touchstart", (event) => {
    touchStartX = event.changedTouches[0]?.screenX ?? null;
  }, { passive: true });
  document.addEventListener("touchend", (event) => {
    const endX = event.changedTouches[0]?.screenX;
    if (touchStartX === null || endX === undefined) return;
    const delta = endX - touchStartX;
    if (Math.abs(delta) > 65) delta < 0 ? next() : previous();
    touchStartX = null;
  }, { passive: true });

  showSlide(current, false);
})();
