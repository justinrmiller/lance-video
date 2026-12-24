// lance-video landing site: CLI colouring, hero typing bar, theme picker,
// Workflow/Storage switcher, interactive 6-step walkthrough, and copy buttons.
// Plain ES2020, no dependencies.
"use strict";

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

/* ----------------------------------------------------------- CLI colours */

const CLI_TOKEN = /(#[^\n]*)|("(?:[^"\\]|\\.)*"?|'[^']*'?)|(--?[A-Za-z0-9-]+)|(\b(?:uv|run|lance-video|git|cd|python)\b)|(\b(?:ingest|search|mindmap|analyze|info|reindex|ui|sync|clone)\b)/g;

function highlightCli(text) {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  let html = "";
  let last = 0;
  for (const m of text.matchAll(CLI_TOKEN)) {
    const [tok, comment, str, flag, cmd, sub] = m;
    let cls = null;
    if (comment) cls = "com";
    else if (str) cls = "str";
    else if (flag) cls = "flag";
    else if (cmd) cls = "cmd";
    else if (sub) cls = "sub";
    html += esc(text.slice(last, m.index));
    html += cls ? `<span class="${cls}">${esc(tok)}</span>` : esc(tok);
    last = m.index + tok.length;
  }
  return html + esc(text.slice(last));
}

document.querySelectorAll("code.cli").forEach((el) => {
  el.innerHTML = highlightCli(el.textContent);
});

/* --------------------------------------------------------- Theme picker */

(() => {
  const select = document.getElementById("theme-select");
  const api = window.LanceVideoTheme;
  if (!api) return;
  api.syncShots();
  if (!select) return;
  select.value = api.current();
  select.addEventListener("change", () => api.apply(select.value, true));
})();

/* ---------------------------------------------------------- Typing bar */

(() => {
  const typed = document.getElementById("typed");
  const chip = document.querySelector(".run-chip");
  if (!typed || !chip) return;
  const commands = [
    'lance-video search "tidepools at sunset" --mode multi',
    "lance-video ingest ./videos",
    "lance-video mindmap",
    "lance-video analyze",
    'lance-video search "a skeleton in the cellar" --mood frightening',
    'lance-video search "expert systems" --mode text --limit 5',
    'lance-video search --image ./frame.jpg --mode visual --filter "start_s >= 60"',
    'lance-video search "soldering switches" --mode multi --visual-weight 0.4',
    "lance-video ui --db-path ./lance-video.db",
  ];

  let idx = 0;
  let shown = commands[0].length;
  let timer = 0;
  let visible = false;

  function show(text) {
    typed.innerHTML = highlightCli(text);
    typed.scrollLeft = typed.scrollWidth;
    typed.classList.toggle("scrolled", typed.scrollLeft > 0);
  }

  function next() {
    idx = (idx + 1) % commands.length;
    shown = 0;
    typed.classList.add("caret");
    tick();
  }

  function finish() {
    typed.classList.remove("caret");
    chip.classList.add("pressed");
    setTimeout(() => chip.classList.remove("pressed"), 180);
    timer = setTimeout(next, 2400);
  }

  function tick() {
    const cmd = commands[idx];
    if (shown >= cmd.length) return finish();
    shown += 1;
    show(cmd.slice(0, shown));
    timer = setTimeout(tick, 28 + Math.random() * 34);
  }

  function update() {
    clearTimeout(timer);
    if (reducedMotion.matches || !visible || document.hidden) {
      typed.classList.remove("caret");
      if (reducedMotion.matches) {
        shown = commands[idx].length;
        show(commands[idx]);
      }
      return;
    }
    if (shown >= commands[idx].length) timer = setTimeout(finish, 1800);
    else {
      typed.classList.add("caret");
      tick();
    }
  }

  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    update();
  }).observe(typed);
  document.addEventListener("visibilitychange", update);
  reducedMotion.addEventListener?.("change", update);
})();

/* ------------------------------------------- Workflow / Storage switch */

(() => {
  const tabs = Array.from(document.querySelectorAll('[role="tab"][aria-controls^="panel-"]'));
  if (!tabs.length) return;

  function activate(tab) {
    tabs.forEach((t) => {
      const selected = t === tab;
      t.setAttribute("aria-selected", String(selected));
      t.tabIndex = selected ? 0 : -1;
      const panel = document.getElementById(t.getAttribute("aria-controls"));
      if (panel) panel.hidden = !selected;
    });
  }

  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => activate(tab));
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const dir = e.key === "ArrowRight" ? 1 : -1;
        const target = tabs[(i + dir + tabs.length) % tabs.length];
        activate(target);
        target.focus();
      }
    });
  });
})();

/* ------------------------------------------------ Interactive 6 steps */

(() => {
  const STAGES = {
    scan: {
      head: "Step 01 · Find videos",
      title: "Find new videos and skip ones you already indexed",
      desc: "Walks your folder for matching video files and checks their duration, size, and format. If a video is already in the database with the same settings, it gets skipped so re-running ingest stays fast.",
      inText: "Include and exclude patterns, or --force to re-index",
      outText: "A queue of new or changed video files",
    },
    transcribe: {
      head: "Step 02 · Transcribe",
      title: "Turn speech into a timestamped transcript",
      desc: "Listens to each video locally and records every word with its start and end time. Runs on CUDA or Apple Silicon if you have it, or on the CPU.",
      inText: "Whisper model size (default small.en)",
      outText: "Spoken words with exact timestamps",
    },
    split: {
      head: "Step 03 · Split by meaning",
      title: "Cut where the subject or scene changes",
      desc: "A local model reads the transcript, looks at each shot, and decides where a new part begins, however long the last one was. Every part gets a title and a one-sentence summary. You can also cut at fixed lengths, which needs no model.",
      inText: "semantic or fixed, and whether to describe the pictures",
      outText: "Titled parts matched to transcript text",
    },
    clips: {
      head: "Step 04 · Cut media",
      title: "Create a playable clip and frames for every part",
      desc: "Extracts an MP4 clip and one or more still frames for each part, aligned cleanly to the start and end timestamps so playback matches the search hit.",
      inText: "Frames per part, position, JPEG quality, max image size",
      outText: "A playable MP4 clip and JPEG frames per part",
    },
    index: {
      head: "Step 05 · Index",
      title: "Make both speech and visuals searchable",
      desc: "Builds search vectors for what was said and for what appears in each frame, so you can search by phrasing, exact words, a visual description, or a reference image.",
      inText: "Local text and vision models (cached after first run)",
      outText: "Semantic search vectors for text and images",
    },
    save: {
      head: "Step 06 · Save",
      title: "Store everything in LanceDB and update indexes",
      desc: "Saves clips, transcripts, frames, vectors, and the video's mind map together in one LanceDB database, replacing old rows cleanly if you re-index a video. Any missing search indexes are built once the batch finishes.",
      inText: "Local folder path or s3:// bucket URL",
      outText: "A ready-to-search LanceDB store",
    },
  };

  const buttons = Array.from(document.querySelectorAll(".stage-btn[data-stage]"));
  const head = document.getElementById("stage-detail-head");
  const title = document.getElementById("stage-detail-title");
  const desc = document.getElementById("stage-detail-desc");
  const inEl = document.getElementById("stage-detail-in");
  const outEl = document.getElementById("stage-detail-out");
  if (!buttons.length || !head || !title || !desc || !inEl || !outEl) return;

  function showStage(key) {
    const info = STAGES[key];
    if (!info) return;
    buttons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.stage === key)));
    head.textContent = info.head;
    title.textContent = info.title;
    desc.textContent = info.desc;
    inEl.textContent = info.inText;
    outEl.textContent = info.outText;
  }

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => showStage(btn.dataset.stage));
  });
})();

/* ----------------------------------------------------- Copy buttons */

document.querySelectorAll(".copy-btn[data-copy]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const text = btn.dataset.copy;
    const prev = btn.textContent;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.append(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    btn.textContent = "Copied";
    btn.classList.add("copied");
    setTimeout(() => {
      btn.textContent = prev;
      btn.classList.remove("copied");
    }, 1500);
  });
});
