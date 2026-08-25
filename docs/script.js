const copyButton = document.querySelector(".copy-button");

if (copyButton) {
  copyButton.addEventListener("click", async () => {
    const target = document.getElementById(copyButton.dataset.copyTarget);
    if (!target) {
      throw new Error(`Missing citation target: ${copyButton.dataset.copyTarget}`);
    }

    await navigator.clipboard.writeText(target.innerText.trim());
    copyButton.textContent = "Copied";
    window.setTimeout(() => {
      copyButton.textContent = "Copy";
    }, 1400);
  });
}

const navLinks = Array.from(document.querySelectorAll(".navlinks a"));
const watchedSections = navLinks
  .map((link) => document.querySelector(link.getAttribute("href")))
  .filter(Boolean);

if (watchedSections.length && "IntersectionObserver" in window) {
  const scrollSpy = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        navLinks.forEach((link) => {
          link.classList.toggle("is-active", link.getAttribute("href") === `#${entry.target.id}`);
        });
      }
    },
    { rootMargin: "-42% 0px -52% 0px" }
  );
  watchedSections.forEach((section) => scrollSpy.observe(section));
}

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const revealTargets = document.querySelectorAll(
  ".section-heading, .paper-figure, .method-steps, .result-spotlight, .table-wrap, .result-notes, .takeaway, .formula-card, .method-note, .case-prompt, .case-grid"
);

if (!reducedMotion && "IntersectionObserver" in window) {
  revealTargets.forEach((element) => element.classList.add("reveal"));
  const revealer = new IntersectionObserver(
    (entries, observer) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        entry.target.classList.add("is-visible");
        observer.unobserve(entry.target);
      }
    },
    { rootMargin: "0px 0px -10% 0px", threshold: 0.08 }
  );
  revealTargets.forEach((element) => revealer.observe(element));
}

const video = document.getElementById("overview-video");
const videoToggle = document.querySelector(".video-toggle");

if (video && videoToggle) {
  if (reducedMotion) {
    video.pause();
    videoToggle.classList.add("is-paused");
    videoToggle.setAttribute("aria-pressed", "true");
    videoToggle.setAttribute("aria-label", "Play overview animation");
  }

  videoToggle.addEventListener("click", () => {
    if (video.paused) {
      video.play();
      videoToggle.classList.remove("is-paused");
      videoToggle.setAttribute("aria-pressed", "false");
      videoToggle.setAttribute("aria-label", "Pause overview animation");
      return;
    }

    video.pause();
    videoToggle.classList.add("is-paused");
    videoToggle.setAttribute("aria-pressed", "true");
    videoToggle.setAttribute("aria-label", "Play overview animation");
  });
}
