// Applies the saved or URL-selected theme before first paint to avoid flash.
// Works alongside styles.css (which falls back to prefers-color-scheme with JS off).
(() => {
  "use strict";
  const KEY = "lance-video-theme";
  const VALID = new Set(["auto", "light", "dark"]);
  const media = window.matchMedia("(prefers-color-scheme: dark)");
  const root = document.documentElement;
  root.classList.add("js");

  function readQueryTheme() {
    try {
      const t = new URLSearchParams(window.location.search).get("theme");
      return t && (t === "light" || t === "dark" || t === "auto") ? t : null;
    } catch {
      return null;
    }
  }

  function readSaved() {
    try {
      const t = localStorage.getItem(KEY);
      return t && VALID.has(t) ? t : "auto";
    } catch {
      return "auto";
    }
  }

  let currentChoice = readQueryTheme() || readSaved();
  const hasQueryOverride = readQueryTheme() !== null;

  function effectiveTheme(choice) {
    if (choice === "light" || choice === "dark") return choice;
    return media.matches ? "dark" : "light";
  }

  function syncShots(eff) {
    document.querySelectorAll("img[data-shot]").forEach((img) => {
      const target = eff === "dark" ? img.dataset.dark : img.dataset.light;
      if (target && img.getAttribute("src") !== target) {
        img.setAttribute("src", target);
      }
    });
    document.querySelectorAll("source[data-shot-source]").forEach((src) => {
      const want = eff === "dark" ? src.dataset.dark : src.dataset.light;
      if (want) {
        src.setAttribute("media", "all");
        src.setAttribute("srcset", want);
      }
    });
  }

  function apply(choice, persist = true) {
    if (!VALID.has(choice)) choice = "auto";
    currentChoice = choice;
    const eff = effectiveTheme(choice);
    if (choice === "auto") {
      root.removeAttribute("data-theme");
    } else {
      root.setAttribute("data-theme", choice);
    }
    root.style.colorScheme = eff;
    if (persist && !hasQueryOverride) {
      try {
        localStorage.setItem(KEY, choice);
      } catch {
        // Storage blocked; ignore silently.
      }
    }
    syncShots(eff);
    document.dispatchEvent(new CustomEvent("lv-themechange", { detail: { choice, effective: eff } }));
    return eff;
  }

  apply(currentChoice, false);
  media.addEventListener?.("change", () => {
    if (currentChoice === "auto") apply("auto", false);
  });

  window.LanceVideoTheme = {
    apply,
    current: () => currentChoice,
    effective: () => effectiveTheme(currentChoice),
    syncShots: () => syncShots(effectiveTheme(currentChoice)),
  };
})();
