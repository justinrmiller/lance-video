// lance-video landing site: CLI colouring, hero typing bar, theme picker,
// Pipeline/Storage switcher, interactive 8-stage inspector, and copy buttons.
// Plain ES2020, no dependencies.
"use strict";

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

/* ----------------------------------------------------------- CLI colours */

const CLI_TOKEN = /(#[^\n]*)|("(?:[^"\\]|\\.)*"?|'[^']*'?)|(--?[A-Za-z0-9-]+)|(\b(?:uv|run|lance-video|git|cd|python)\b)|(\b(?:ingest|search|info|reindex|ui|sync|clone)\b)/g;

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
    'lance-video search "columnar blob storage" --mode multi',
    "lance-video ingest ./videos --segment-seconds 30",
    'lance-video search "expert systems" --mode text --limit 5',
    'lance-video search --image ./query.jpg --mode visual --filter "start_s >= 60"',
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

/* ------------------------------------------- Pipeline / Storage switch */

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

/* ------------------------------------------------ Interactive 8 stages */

(() => {
  const STAGES = {
    probe: {
      head: "Stage 01 · ProbeStage (probe.py)",
      title: "Inspect container metadata and short-circuit repeats",
      desc: "Runs ffprobe to read duration, frame rate, resolution, codec, and byte size. If the video is already stored with matching segment_seconds and overlap_seconds (unless --force), sets ctx.skipped = True so every downstream stage skips cleanly.",
      inText: "ctx.path, existing videos row",
      outText: "ctx.meta, ctx.skipped",
    },
    transcribe: {
      head: "Stage 02 · TranscribeStage (transcribe.py)",
      title: "Word-timestamped speech recognition with faster-whisper",
      desc: "Calls the lazy process-cached WhisperTranscriber with word_timestamps=True, dropping any words lacking start/end bounds. Automatically maps Apple Silicon mps to cpu so CTranslate2 never crashes.",
      inText: "ctx.path, ctx.meta",
      outText: "ctx.transcript (words + detected language)",
    },
    segment: {
      head: "Stage 03 · SegmentStage (segmenter.py)",
      title: "Split duration into overlapping, sentence-aware windows",
      desc: "Pure windowing logic computes [start, end) intervals with optional short-tail merging and sentence-boundary snapping, then maps overlapping transcript words and picks each keyframe timestamp.",
      inText: "ctx.meta.duration_s, ctx.transcript, SegmentationConfig",
      outText: "ctx.segments (WorkingSegment list)",
    },
    clip: {
      head: "Stage 04 · ClipStage (clipper.py)",
      title: "Cut frame-accurate MP4 clips for inline playback",
      desc: "Calls extract_clip_bytes(..., precise=True), skipping stream copy and using two-stage accurate ffmpeg seeking (libx264 veryfast + AAC + faststart) so each clip matches its transcript window.",
      inText: "ctx.path, segment [start_s, end_s)",
      outText: "segment.clip_bytes (MP4 bytes)",
    },
    frame: {
      head: "Stage 05 · FrameStage (frames.py)",
      title: "Extract representative JPEG keyframes",
      desc: "Uses two-stage frame-accurate ffmpeg seeking at keyframe_t_s, downscales the long edge to max_long_edge with Lanczos resampling, and keeps both the JPEG bytes and in-memory PIL image.",
      inText: "ctx.path, segment.keyframe_t_s, FrameSamplingConfig",
      outText: "segment.keyframe_jpeg, segment.frame_image",
    },
    embed_text: {
      head: "Stage 06 · EmbedTextStage (embed_text.py)",
      title: "Encode segment transcripts with e5-instruct",
      desc: "Encodes raw segment passages into L2-normalized 1024-d float32 vectors (queries get the asymmetric Instruct prefix at search time) and asserts the output count matches len(ctx.segments).",
      inText: "segment.text list",
      outText: "segment.text_embedding (float32[1024])",
    },
    embed_vision: {
      head: "Stage 07 · EmbedVisionStage (embed_vision.py)",
      title: "Encode keyframes into SigLIP 2 cross-modal space",
      desc: "Batches all PIL keyframes through SigLIP 2's image tower into L2-normalized 1152-d float32 vectors shared with its text tower, handling both raw tensors and ModelOutput objects.",
      inText: "segment.frame_image list",
      outText: "segment.visual_embedding (float32[1152])",
    },
    write: {
      head: "Stage 08 · WriteStage (stages.py + store.py)",
      title: "Upsert video row and segment rows into LanceDB",
      desc: "Runs only when every segment has its clip, keyframe, and both embeddings. Replaces the video row and deletes/re-adds all segments scoped to that video_id so re-segmentation cleans up stale rows.",
      inText: "ctx.meta, ctx.transcript, populated ctx.segments",
      outText: "videos & segments rows (Blob V2/V1)",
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
