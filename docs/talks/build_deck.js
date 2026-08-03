const pptxgen = require("pptxgenjs");

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.author = "Justin Miller";
pres.title = "Hundreds of Millions of Multimodal Embeddings";

// ---------------------------------------------------------------- palette
const INK = "0D1B1F"; // deep teal-black, dark backgrounds
const DEEP = "0E4C54"; // deep teal, headings on light
const MINT = "00A896"; // primary accent
const AMBER = "F2B441"; // sharp accent, used sparingly
const LIGHT = "FFFFFF"; // content background
const TINT = "EFF5F4"; // card fill on light
const TINT2 = "16323A"; // card fill on dark
const MUTED = "5C6B6C"; // secondary text on light
const ICE = "BFD8D6"; // secondary text on dark

const H = "Arial";
const B = "Calibri";
const M = "Courier New";

const SW = 13.33;
const SH = 7.5;
const MG = 0.62;
const CW = SW - MG * 2;

const shadow = () => ({ type: "outer", color: "0D1B1F", blur: 10, offset: 2, angle: 90, opacity: 0.1 });

// ------------------------------------------------------------- primitives
function dark(slide) {
  slide.background = { color: INK };
}

function motif(slide, x, y, cols, rows, opts = {}) {
  // repeating column-grid motif: tiny cells standing in for a columnar layout
  const cell = opts.cell || 0.17;
  const gap = opts.gap || 0.07;
  const on = opts.on || MINT;
  const off = opts.off || TINT2;
  const hot = opts.hot || AMBER;
  const seedCols = opts.hotCols || [];
  for (let c = 0; c < cols; c++) {
    for (let r = 0; r < rows; r++) {
      const isHot = seedCols.includes(c) && r % 3 !== 2;
      const lit = (c * 7 + r * 5) % 4 === 0;
      slide.addShape(pres.ShapeType.rect, {
        x: x + c * (cell + gap),
        y: y + r * (cell + gap),
        w: cell,
        h: cell,
        fill: { color: isHot ? hot : lit ? on : off },
        line: { type: "none" },
      });
    }
  }
}

function kicker(slide, text, color) {
  slide.addText(text.toUpperCase(), {
    x: MG,
    y: 0.42,
    w: CW,
    h: 0.26,
    fontFace: H,
    fontSize: 11,
    bold: true,
    charSpacing: 2.4,
    color: color || MINT,
    margin: 0,
  });
}

function title(slide, text, opts = {}) {
  slide.addText(text, {
    x: MG,
    y: opts.y || 0.72,
    w: opts.w || CW,
    h: opts.h || 0.72,
    fontFace: H,
    fontSize: opts.size || 32,
    bold: true,
    color: opts.color || INK,
    margin: 0,
    valign: "top",
  });
}

function content(kick, ttl) {
  const s = pres.addSlide();
  s.background = { color: LIGHT };
  kicker(s, kick, MINT);
  title(s, ttl);
  return s;
}

function card(slide, o) {
  slide.addShape(pres.ShapeType.roundRect, {
    x: o.x,
    y: o.y,
    w: o.w,
    h: o.h,
    rectRadius: 0.08,
    fill: { color: o.fill || TINT },
    line: { type: "none" },
    shadow: o.flat ? undefined : shadow(),
  });
}

function chip(slide, o) {
  slide.addShape(pres.ShapeType.ellipse, {
    x: o.x,
    y: o.y,
    w: o.d,
    h: o.d,
    fill: { color: o.fill || MINT },
    line: { type: "none" },
  });
  slide.addText(o.text, {
    x: o.x,
    y: o.y,
    w: o.d,
    h: o.d,
    align: "center",
    valign: "middle",
    fontFace: H,
    fontSize: o.size || 13,
    bold: true,
    color: o.color || "FFFFFF",
    margin: 0,
  });
}

function body(slide, text, o) {
  slide.addText(text, {
    x: o.x,
    y: o.y,
    w: o.w,
    h: o.h,
    fontFace: B,
    fontSize: o.size || 14,
    color: o.color || MUTED,
    lineSpacing: o.lineSpacing || 19,
    margin: 0,
    valign: o.valign || "top",
    align: o.align,
    bold: o.bold,
  });
}

function bullets(slide, items, o) {
  slide.addText(
    items.map((t, i) => ({
      text: t,
      options: { bullet: true, breakLine: i !== items.length - 1 },
    })),
    {
      x: o.x,
      y: o.y,
      w: o.w,
      h: o.h,
      fontFace: B,
      fontSize: o.size || 14,
      color: o.color || MUTED,
      paraSpaceAfter: o.gap === undefined ? 7 : o.gap,
      lineSpacing: o.lineSpacing || 19,
      margin: 0,
    }
  );
}

function label(slide, text, o) {
  slide.addText(text, {
    x: o.x,
    y: o.y,
    w: o.w,
    h: o.h || 0.26,
    fontFace: H,
    fontSize: o.size || 13,
    bold: true,
    color: o.color || DEEP,
    margin: 0,
    valign: "middle",
  });
}

function mono(slide, text, o) {
  slide.addText(text, {
    x: o.x,
    y: o.y,
    w: o.w,
    h: o.h,
    fontFace: M,
    fontSize: o.size || 11,
    color: o.color || DEEP,
    margin: 0,
    lineSpacing: o.lineSpacing || 16,
    valign: o.valign || "top",
  });
}

function footer(slide, text) {
  slide.addText(text, {
    x: MG,
    y: SH - 0.52,
    w: CW,
    h: 0.26,
    fontFace: B,
    fontSize: 10,
    italic: true,
    color: "8A9A99",
    margin: 0,
  });
}

function divider(num, ttl, sub) {
  const s = pres.addSlide();
  dark(s);
  motif(s, 9.5, 1.15, 5, 6, { hotCols: [1, 3] });
  s.addText(num, {
    x: MG,
    y: 2.0,
    w: 2,
    h: 0.9,
    fontFace: H,
    fontSize: 56,
    bold: true,
    color: MINT,
    margin: 0,
  });
  s.addText(ttl, {
    x: MG,
    y: 3.0,
    w: 8.2,
    h: 1.0,
    fontFace: H,
    fontSize: 40,
    bold: true,
    color: "FFFFFF",
    margin: 0,
  });
  body(s, sub, { x: MG, y: 4.1, w: 7.6, h: 0.9, color: ICE, size: 16 });
  return s;
}

// ============================================================== 1 · title
{
  const s = pres.addSlide();
  dark(s);
  motif(s, 9.55, 1.55, 5, 7, { hotCols: [2], cell: 0.19, gap: 0.08 });
  s.addText("MULTIMODAL RETRIEVAL AT SCALE", {
    x: MG,
    y: 1.35,
    w: 8.4,
    h: 0.3,
    fontFace: H,
    fontSize: 12,
    bold: true,
    charSpacing: 2.6,
    color: MINT,
    margin: 0,
  });
  s.addText("Hundreds of Millions of\nMultimodal Embeddings", {
    x: MG,
    y: 1.95,
    w: 8.5,
    h: 1.9,
    fontFace: H,
    fontSize: 42,
    bold: true,
    color: "FFFFFF",
    lineSpacing: 48,
    margin: 0,
  });
  body(
    s,
    "Where traditional vector stores run out of road — and how the columnar Lance format handles storage, indexing, and filtered search at that size.",
    { x: MG, y: 4.05, w: 8.2, h: 0.9, color: ICE, size: 16, lineSpacing: 24 }
  );
  s.addShape(pres.ShapeType.rect, {
    x: MG,
    y: 5.35,
    w: 0.42,
    h: 0.05,
    fill: { color: AMBER },
    line: { type: "none" },
  });
  s.addText("Justin Miller", {
    x: MG,
    y: 5.6,
    w: 6,
    h: 0.36,
    fontFace: H,
    fontSize: 19,
    bold: true,
    color: "FFFFFF",
    margin: 0,
  });
  body(s, "Senior Software Engineer, LanceDB", {
    x: MG,
    y: 5.98,
    w: 6,
    h: 0.32,
    color: ICE,
    size: 14,
  });
  s.addNotes(
    "Framing: this is a systems talk, not a model talk. Everything here is about what happens after the embeddings exist. Two threads run through it: the Lance format itself, and a real open-source video search pipeline (video-lance) that exercises every part of it."
  );
}

// ============================================================== 2 · agenda
{
  const s = content("Roadmap", "Five questions, in order");
  const rows = [
    ["01", "What actually breaks", "Where the vector-DB-plus-blob-store-plus-metadata-DB stack stops scaling."],
    ["02", "Storage layout", "Pages instead of row groups, adaptive encodings, blobs, zero-copy reads."],
    ["03", "Index tradeoffs", "IVF-PQ and HNSW variants: memory, build cost, recall, update behaviour."],
    ["04", "Filtered search", "Predicate pushdown, prefilter vs postfilter, scalar and full-text indexes."],
    ["05", "Production reality", "Versioning, ingestion patterns, and the pitfalls that cost us time."],
  ];
  let y = 1.72;
  rows.forEach(([n, h, d]) => {
    card(s, { x: MG, y, w: CW, h: 0.86 });
    chip(s, { x: MG + 0.28, y: y + 0.19, d: 0.48, text: n, fill: DEEP, size: 12 });
    label(s, h, { x: MG + 0.95, y: y + 0.13, w: 3.3, h: 0.3, size: 15 });
    body(s, d, { x: MG + 4.35, y: y + 0.19, w: CW - 4.75, h: 0.5, size: 13.5 });
    y += 1.0;
  });
  s.addNotes("Signpost the talk. The last section is the one people remember — leave time for it.");
}

// ======================================================== 3 · the workload
{
  const s = content("The workload", "What a real multimodal corpus looks like");
  const stats = [
    ["100M+", "embeddings", "text, image, and audio vectors in one logical corpus"],
    ["1152-d", "per vector", "SigLIP 2 image vectors; 1024-d for e5 text vectors"],
    ["2.3 TB", "of raw vectors", "500M x 1152-d float32 — before any index is built"],
    ["10-100x", "payload", "the clips, frames, and audio the vectors point at"],
  ];
  let x = MG;
  const w = (CW - 0.3 * 3) / 4;
  stats.forEach(([big, small, desc]) => {
    card(s, { x, y: 1.75, w, h: 2.65 });
    s.addText(big, {
      x: x + 0.25,
      y: 2.05,
      w: w - 0.5,
      h: 0.78,
      fontFace: H,
      fontSize: 36,
      bold: true,
      color: DEEP,
      margin: 0,
    });
    label(s, small, { x: x + 0.25, y: 2.9, w: w - 0.5, h: 0.28, color: MINT, size: 13 });
    body(s, desc, { x: x + 0.25, y: 3.3, w: w - 0.5, h: 0.9, size: 12.5, lineSpacing: 16 });
    x += w + 0.3;
  });

  card(s, { x: MG, y: 4.72, w: CW, h: 1.85, fill: INK });
  label(s, "The uncomfortable arithmetic", {
    x: MG + 0.4,
    y: 4.98,
    w: 5,
    h: 0.3,
    color: AMBER,
    size: 14,
  });
  mono(
    s,
    "500,000,000 vectors  x  1152 dims  x  4 bytes  =  2,304 GB",
    { x: MG + 0.4, y: 5.4, w: CW - 0.8, h: 0.32, color: "FFFFFF", size: 15 }
  );
  body(
    s,
    "That is the float32 payload alone: no index structures, no metadata, no keyframes, no clips. Whatever you do next has to survive not fitting in memory.",
    { x: MG + 0.4, y: 5.84, w: CW - 0.8, h: 0.55, color: ICE, size: 13 }
  );
  s.addNotes(
    "Land the point that the interesting constraint is arithmetic, not algorithms. Once the vectors alone exceed RAM on any sane box, a design that assumes a memory-resident index is already out."
  );
}

// ====================================================== 4 · growth chart
{
  const s = content("The workload", "Raw vector bytes, before you index anything");
  s.addChart(
    pres.ChartType.bar,
    [
      {
        name: "Raw float32 payload (GB)",
        labels: ["10M", "50M", "100M", "250M", "500M"],
        values: [46.1, 230.4, 460.8, 1152, 2304],
      },
    ],
    {
      x: MG,
      y: 1.8,
      w: 7.5,
      h: 4.6,
      barDir: "col",
      chartColors: [MINT, MINT, MINT, DEEP, DEEP],
      varyColors: true,
      showValue: true,
      dataLabelPosition: "outEnd",
      dataLabelColor: DEEP,
      dataLabelFontFace: B,
      dataLabelFontSize: 11,
      showLegend: false,
      showTitle: false,
      catAxisLabelColor: MUTED,
      valAxisLabelColor: MUTED,
      catAxisLabelFontFace: B,
      valAxisLabelFontFace: B,
      catAxisLabelFontSize: 12,
      valAxisLabelFontSize: 11,
      valGridLine: { color: "E2EAE9", size: 1 },
      catGridLine: { style: "none" },
      valAxisMaxVal: 2600,
      valAxisMinVal: 0,
      valAxisMajorUnit: 500,
      barGapWidthPct: 55,
    }
  );

  card(s, { x: 8.45, y: 1.8, w: CW + MG - 8.45, h: 4.6 });
  label(s, "Read this as a floor", { x: 8.8, y: 2.05, w: 3.7, h: 0.3, size: 15 });
  bullets(
    s,
    [
      "1152-d SigLIP 2 vectors, float32, decimal GB.",
      "An IVF-PQ index adds centroids and codes; an HNSW graph adds edges — both on top of this.",
      "Payload (clips, frames, audio) is typically an order of magnitude larger again.",
      "Re-embedding with a new model doubles it until the old column is dropped.",
    ],
    { x: 8.8, y: 2.5, w: 3.5, h: 3.4, size: 12.5, lineSpacing: 17, gap: 10 }
  );
  footer(s, "Arithmetic, not a benchmark — vector count x dimensions x 4 bytes.");
  s.addNotes(
    "Deliberately not a benchmark: it is multiplication. The point is that the shape of the curve is set before you pick a database, so storage layout is a first-class decision rather than an implementation detail."
  );
}

// ================================================= 5 · three-system sprawl
{
  const s = content("What breaks", "The three-system stack everybody starts with");
  const cols = [
    ["Vector DB", "vectors + a little metadata", ["Index in RAM", "Opaque storage", "Rebuild to change anything"], MINT],
    ["Object store", "images, clips, audio, frames", ["No query surface", "One GET per row", "Lifecycle drift"], DEEP],
    ["Relational DB", "the metadata of record", ["Joins across systems", "Filters land in the wrong tier", "Own backup story"], "8A5A2B"],
  ];
  let x = MG;
  const w = (CW - 0.36 * 2) / 3;
  cols.forEach(([h, sub, items, c]) => {
    card(s, { x, y: 1.75, w, h: 2.85 });
    label(s, h, { x: x + 0.3, y: 2.0, w: w - 0.6, h: 0.32, color: c, size: 17 });
    body(s, sub, { x: x + 0.3, y: 2.36, w: w - 0.6, h: 0.3, size: 12.5 });
    bullets(s, items, { x: x + 0.3, y: 2.8, w: w - 0.6, h: 1.6, size: 13 });
    x += w + 0.36;
  });

  card(s, { x: MG, y: 4.85, w: CW, h: 1.35, fill: INK });
  label(s, "Three copies of the truth, three failure modes, one join key", {
    x: MG + 0.4,
    y: 5.08,
    w: CW - 0.8,
    h: 0.32,
    color: AMBER,
    size: 15,
  });
  body(
    s,
    "Every consistency bug in this stack shows up as a search result that points at an object that no longer exists — or at the wrong one.",
    { x: MG + 0.4, y: 5.46, w: CW - 0.8, h: 0.5, color: ICE, size: 13 }
  );
  s.addNotes(
    "Ask for a show of hands on who runs this stack. The failure everyone recognises is the dangling reference: search says row 41,332,908, the object store 404s, and nothing in the vector DB knows."
  );
}

// ===================================================== 6 · failure modes
{
  const s = content("What breaks", "Six things that stop working around 100M");
  const items = [
    ["01", "Memory-resident indexes", "HNSW graphs want to live in RAM. At 100M+ that is a fleet, not a node."],
    ["02", "No random access", "Row-group formats make you read megabytes to answer a single-row lookup."],
    ["03", "Filtered ANN degrades", "Postfiltering a top-k that was never selective returns an empty page."],
    ["04", "No versioning", "\"Which embedding model produced this row?\" has no answer in the data."],
    ["05", "Re-embedding is a rebuild", "A new model means a full rewrite plus a full reindex, offline."],
    ["06", "Ingest amplifies writes", "Small batches fragment; large batches stall the writer and the index."],
  ];
  const w = (CW - 0.36) / 2;
  items.forEach(([n, h, d], i) => {
    const x = MG + (i % 2) * (w + 0.36);
    const y = 1.75 + Math.floor(i / 2) * 1.58;
    card(s, { x, y, w, h: 1.4 });
    chip(s, { x: x + 0.28, y: y + 0.42, d: 0.5, text: n, fill: i % 2 ? DEEP : MINT, size: 12 });
    label(s, h, { x: x + 0.96, y: y + 0.28, w: w - 1.24, h: 0.3, size: 15 });
    body(s, d, { x: x + 0.96, y: y + 0.66, w: w - 1.26, h: 0.62, size: 12.5, lineSpacing: 16 });
  });
  s.addNotes(
    "These six map one-to-one onto the rest of the deck. Storage layout answers 2 and 6, index choice answers 1, filtered search answers 3, versioning answers 4 and 5."
  );
}

// ========================================================== divider: format
divider("01", "The format", "Columnar storage designed for random access, not just for scans.");

// ======================================================== 7 · lance in one
{
  const s = content("Lance", "One table, all four things");
  const items = [
    ["Vectors", "Fixed-size lists of float32 — contiguous, and decoded straight into Arrow buffers."],
    ["Payload", "Images, clips, and audio as blob-encoded columns stored out of line."],
    ["Metadata", "Ordinary typed columns, filterable with SQL and backed by scalar indexes."],
    ["History", "Every write is a new version of the dataset; old versions stay readable."],
  ];
  let y = 1.78;
  items.forEach(([h, d], i) => {
    card(s, { x: MG, y, w: 8.15, h: 0.92 });
    chip(s, { x: MG + 0.3, y: y + 0.22, d: 0.48, text: String(i + 1), fill: i % 2 ? DEEP : MINT, size: 13 });
    label(s, h, { x: MG + 0.98, y: y + 0.17, w: 1.9, h: 0.3, size: 15 });
    body(s, d, { x: MG + 2.9, y: y + 0.24, w: 5.05, h: 0.55, size: 12.5, lineSpacing: 16 });
    y += 1.06;
  });

  card(s, { x: 9.05, y: 1.78, w: CW + MG - 9.05, h: 4.24, fill: INK });
  label(s, "Why it matters", { x: 9.38, y: 2.06, w: 3, h: 0.3, color: AMBER, size: 15 });
  body(
    s,
    "The join key disappears. A search result and the bytes it refers to are the same row, written in the same transaction, in the same version of the same dataset.\n\nThat is the whole argument for putting multimodal data in a columnar format instead of splitting it across three systems.",
    { x: 9.38, y: 2.5, w: 3.3, h: 3.2, color: ICE, size: 13, lineSpacing: 18 }
  );
  s.addNotes(
    "Lance is open source and Arrow-native; LanceDB is the database built on it. The design bet is that AI workloads are random-access workloads, which is not what the previous generation of columnar formats optimised for."
  );
}

// ================================================ 8 · pages not row groups
{
  const s = content("Storage layout", "Pages, not row groups");
  const w = (CW - 0.36) / 2;
  card(s, { x: MG, y: 1.75, w, h: 3.45 });
  label(s, "Parquet-style row groups", { x: MG + 0.32, y: 2.0, w: w - 0.64, h: 0.3, color: MUTED, size: 16 });
  bullets(
    s,
    [
      "Rows are grouped first, then split into column chunks.",
      "A row group is the unit of both compression and access.",
      "Reading one row means touching every column chunk in its group.",
      "Great for full scans; expensive for point lookups.",
    ],
    { x: MG + 0.32, y: 2.45, w: w - 0.64, h: 2.5, size: 13.5 }
  );

  card(s, { x: MG + w + 0.36, y: 1.75, w, h: 3.45, fill: INK });
  label(s, "Lance pages", {
    x: MG + w + 0.68,
    y: 2.0,
    w: w - 0.64,
    h: 0.3,
    color: AMBER,
    size: 16,
  });
  bullets(
    s,
    [
      "No row groups. Each column is paged independently.",
      "Columns may have different page counts and layouts.",
      "A contiguous row range costs a small, predictable number of I/O operations.",
      "Tuned for object storage and NVMe, where IOPS are the budget.",
    ],
    { x: MG + w + 0.68, y: 2.45, w: w - 0.64, h: 2.5, size: 13.5, color: ICE }
  );

  card(s, { x: MG, y: 5.35, w: CW, h: 0.98 });
  label(s, "The consequence", { x: MG + 0.35, y: 5.55, w: 2.4, h: 0.28, size: 14 });
  body(
    s,
    "Fetching 100 scattered rows to rerank them is a normal operation, not a table scan you apologise for. Every re-ranking and payload-fetch pattern in this talk depends on that.",
    { x: MG + 2.85, y: 5.6, w: CW - 3.2, h: 0.6, size: 13 }
  );
  s.addNotes(
    "This is the single most important structural difference. Vector search is a random-access workload: the index gives you row ids, and then you need those rows. Row-group formats make that step disproportionately expensive."
  );
}

// ================================================== 9 · structural encodings
{
  const s = content("Storage layout", "Adaptive structural encodings");
  body(
    s,
    "Lance 2.1 picks a structural encoding per column based on the shape of the data, rather than applying one strategy everywhere.",
    { x: MG, y: 1.6, w: 9.6, h: 0.4, size: 14.5 }
  );
  const w = (CW - 0.36) / 2;
  card(s, { x: MG, y: 2.35, w, h: 2.6 });
  chip(s, { x: MG + 0.32, y: 2.6, d: 0.5, text: "S", fill: MINT });
  label(s, "Mini-block", { x: MG + 1.0, y: 2.65, w: 3, h: 0.3, size: 16 });
  bullets(
    s,
    [
      "For small values: scalars, short strings, fixed-width fields.",
      "Many values are packed into one compressible block.",
      "Optimises compression ratio without giving up bounded random access.",
    ],
    { x: MG + 0.32, y: 3.3, w: w - 0.64, h: 1.5, size: 13 }
  );

  card(s, { x: MG + w + 0.36, y: 2.35, w, h: 2.6 });
  chip(s, { x: MG + w + 0.68, y: 2.6, d: 0.5, text: "L", fill: DEEP });
  label(s, "Full-zip", { x: MG + w + 1.36, y: 2.65, w: 3, h: 0.3, size: 16 });
  bullets(
    s,
    [
      "For large values: embeddings, long text, binary payloads.",
      "Values stay individually addressable, not buried in a block.",
      "Optimises random access, which is what vector workloads do.",
    ],
    { x: MG + w + 0.68, y: 3.3, w: w - 0.64, h: 1.5, size: 13 }
  );

  card(s, { x: MG, y: 5.15, w: CW, h: 1.4, fill: INK });
  label(s, "Why two, and not one", { x: MG + 0.4, y: 5.37, w: 4, h: 0.3, color: AMBER, size: 15 });
  body(
    s,
    "A single encoding forces a choice between scan throughput and point-lookup latency. A multimodal table has both kinds of column side by side — a 4-byte timestamp and a 4.6 KB vector — so the format decides per column instead of making you decide per table.",
    { x: MG + 0.4, y: 5.75, w: CW - 0.8, h: 0.7, color: ICE, size: 13, lineSpacing: 18 }
  );
  s.addNotes(
    "If someone asks for the details, point at the Lance research paper on adaptive structural encodings — it covers the NVMe random-access measurements against Parquet and Arrow-style layouts."
  );
}

// ============================================== 10 · vectors and zero-copy
{
  const s = content("Storage layout", "Vectors as first-class columns");
  card(s, { x: MG, y: 1.72, w: 7.4, h: 2.05, fill: INK });
  label(s, "Schema, as stored", { x: MG + 0.36, y: 1.95, w: 4, h: 0.3, color: AMBER, size: 14 });
  mono(
    s,
    'text_embedding    fixed_size_list<float32>[1024]\nvisual_embedding  fixed_size_list<float32>[1152]\nkeyframe_jpeg     large_binary   { "lance-encoding:blob": "true" }\nclip_bytes        large_binary   { "lance-encoding:blob": "true" }',
    { x: MG + 0.36, y: 2.35, w: 6.9, h: 1.3, color: "CFE6E4", size: 11.5, lineSpacing: 18 }
  );

  card(s, { x: MG, y: 3.95, w: 7.4, h: 2.35 });
  label(s, "Fixed-size means contiguous", { x: MG + 0.36, y: 4.18, w: 5, h: 0.3, size: 15 });
  bullets(
    s,
    [
      "The width is in the schema, so there is no per-row length prefix and no offset chase.",
      "Decoding lands in an Arrow buffer that numpy and torch can wrap without a copy.",
      "Scanning a vector column touches only that column — the 4.6 KB payload columns stay on disk.",
    ],
    { x: MG + 0.36, y: 4.62, w: 6.7, h: 1.5, size: 13 }
  );

  card(s, { x: 8.2, y: 1.72, w: CW + MG - 8.2, h: 4.58 });
  label(s, "Zero-copy in practice", { x: 8.55, y: 1.98, w: 4, h: 0.3, size: 15 });
  body(
    s,
    "The expensive part of a query at this scale is rarely the distance arithmetic. It is deserialisation: turning stored bytes into something a model or a reranker can use.",
    { x: 8.55, y: 2.42, w: 3.9, h: 1.1, size: 13, lineSpacing: 18 }
  );
  body(
    s,
    "Arrow-native decoding removes that step for the vector columns, and blob encoding removes it for the payload columns by not reading them at all until you ask.",
    { x: 8.55, y: 3.55, w: 3.9, h: 1.2, size: 13, lineSpacing: 18 }
  );
  card(s, { x: 8.55, y: 4.9, w: 3.55, h: 1.15, fill: INK, flat: true });
  body(
    s,
    "Rule of thumb: if a column is not in your projection, it should cost nothing.",
    { x: 8.8, y: 5.12, w: 3.05, h: 0.8, size: 12.5, color: ICE, lineSpacing: 17 }
  );
  s.addNotes(
    "The schema on this slide is the real video-lance schema — 1024-d e5 text vectors, 1152-d SigLIP 2 image vectors, and two blob columns in the same table."
  );
}

// ========================================================== 11 · blobs
{
  const s = content("Storage layout", "Blob columns: the payload lives in the table");
  const steps = [
    ["Write", "Bytes go into the column. Lance stores them out of line and keeps a descriptor in the column itself."],
    ["Scan", "A normal read returns descriptors, not bytes. Scans stay narrow no matter how big the payload is."],
    ["Take", "Ask for the bytes explicitly, by row id, and only for the rows you are actually going to show."],
  ];
  let x = MG;
  const w = (CW - 0.36 * 2) / 3;
  steps.forEach(([h, d], i) => {
    card(s, { x, y: 1.75, w, h: 2.25 });
    chip(s, { x: x + 0.3, y: 2.0, d: 0.5, text: String(i + 1), fill: i === 1 ? DEEP : MINT });
    label(s, h, { x: x + 0.98, y: 2.05, w: w - 1.2, h: 0.3, size: 16 });
    body(s, d, { x: x + 0.3, y: 2.7, w: w - 0.6, h: 1.15, size: 13, lineSpacing: 17 });
    x += w + 0.36;
  });

  card(s, { x: MG, y: 4.3, w: CW, h: 2.15, fill: INK });
  label(s, "Pitfall #1 — descriptors are not bytes", {
    x: MG + 0.4,
    y: 4.55,
    w: 6,
    h: 0.3,
    color: AMBER,
    size: 15,
  });
  body(
    s,
    "The first thing every new team member hits: reading a blob column the ordinary way returns a descriptor struct, and the code downstream fails somewhere far away. Wrap it once, at the storage boundary, and never read those columns directly again.",
    { x: MG + 0.4, y: 4.95, w: 5.35, h: 1.3, color: ICE, size: 13, lineSpacing: 18 }
  );
  mono(
    s,
    "# one wrapper, used everywhere\nstore.read_segment_blob(\n    tables, segment_id, \"clip_bytes\"\n)\n\n#  -> resolve segment_id to _rowid\n#  -> dataset.take_blobs(col, ids=[rowid])",
    { x: 6.5, y: 4.62, w: 6.2, h: 1.65, color: "CFE6E4", size: 11, lineSpacing: 15 }
  );
  s.addNotes(
    "This is a real pitfall from video-lance: clips and keyframes are Blob V1 columns, and every read goes through one helper. Blob V2 adds inline, packed, dedicated and external placements — worth watching if your payloads are small enough that out-of-line is overkill."
  );
}

// ======================================================= 12 · versioning
{
  const s = content("Storage layout", "Versioning is a storage feature, not a workflow");
  const items = [
    ["Every write is a version", "Appends, updates, deletes, and index builds each commit a new manifest. Readers keep reading the old one."],
    ["Time travel is a read", "Open version 41 and query it. No restore, no snapshot job, no second copy of the data."],
    ["Schema evolution is cheap", "Add a column of new-model embeddings alongside the old one; backfill; cut over; drop the old column."],
    ["Reproducibility is free", "\"Which rows did that eval run see?\" is answerable, because the version it read still exists."],
  ];
  let y = 1.75;
  items.forEach(([h, d], i) => {
    card(s, { x: MG, y, w: CW, h: 1.08 });
    chip(s, { x: MG + 0.3, y: y + 0.28, d: 0.52, text: "v", fill: i % 2 ? DEEP : MINT, size: 15 });
    label(s, h, { x: MG + 1.0, y: y + 0.2, w: 3.6, h: 0.3, size: 15 });
    body(s, d, { x: MG + 4.7, y: y + 0.27, w: CW - 5.1, h: 0.6, size: 13, lineSpacing: 17 });
    y += 1.2;
  });
  footer(s, "The migration pattern that matters: a new embedding model is a new column, not a new database.");
  s.addNotes(
    "Emphasise the migration story. Teams re-embed far more often than they expect to, and the cost of re-embedding is what determines whether they ever upgrade their model."
  );
}

// ========================================================= divider: indexes
divider("02", "The indexes", "IVF-PQ and HNSW are not competitors. They are different budgets.");

// ================================================== 13 · IVF-PQ vs HNSW
{
  const s = content("Index tradeoffs", "IVF-PQ vs HNSW, honestly");
  const w = (CW - 0.36) / 2;
  card(s, { x: MG, y: 1.68, w, h: 3.75, fill: INK });
  label(s, "IVF-PQ", { x: MG + 0.36, y: 1.9, w: 4, h: 0.34, color: AMBER, size: 20 });
  body(s, "Partition, then compress", { x: MG + 0.36, y: 2.27, w: 4, h: 0.28, color: MINT, size: 13, bold: true });
  bullets(
    s,
    [
      "Memory: codes are bytes, not floats — 64x smaller is routine.",
      "Build: k-means over a sample, then encode. Scales with cores.",
      "Recall: tuned with nprobes and a refine pass over true vectors.",
      "Updates: new data lands in new fragments; reindex incrementally.",
      "Weakness: needs rows to train. Small tables get nothing.",
    ],
    { x: MG + 0.36, y: 2.68, w: w - 0.72, h: 2.6, size: 12, color: ICE, lineSpacing: 16, gap: 6 }
  );

  card(s, { x: MG + w + 0.36, y: 1.68, w, h: 3.75 });
  label(s, "HNSW", { x: MG + w + 0.72, y: 1.9, w: 4, h: 0.34, color: DEEP, size: 20 });
  body(s, "Navigate a graph", { x: MG + w + 0.72, y: 2.27, w: 4, h: 0.28, color: MINT, size: 13, bold: true });
  bullets(
    s,
    [
      "Memory: the graph wants residency. That is the cost story.",
      "Build: slower, and harder to parallelise across a large corpus.",
      "Recall: excellent at low latency, tuned with ef_search.",
      "Updates: incremental inserts work; deletes age the graph badly.",
      "Weakness: at hundreds of millions, the graph is your infra bill.",
    ],
    { x: MG + w + 0.72, y: 2.68, w: w - 0.72, h: 2.6, size: 12, lineSpacing: 16, gap: 6 }
  );

  card(s, { x: MG, y: 5.62, w: CW, h: 0.9 });
  body(
    s,
    "Rule of thumb: below ~10M vectors, pick whichever is easier to operate. Above ~100M, the question is not recall — it is how many bytes per vector you are willing to keep resident.",
    { x: MG + 0.35, y: 5.8, w: CW - 0.7, h: 0.6, size: 13.5, color: DEEP, bold: true }
  );
  s.addNotes(
    "The hybrid forms — IVF-HNSW-PQ and IVF-HNSW-SQ — sit between the two: partition first, then use a graph inside each partition. Mention them, but do not spend a slide on them unless asked."
  );
}

// ================================================= 14 · memory chart
{
  const s = content("Index tradeoffs", "Bytes per vector is the real decision");
  s.addChart(
    pres.ChartType.bar,
    [
      {
        name: "Resident bytes for 100M x 1024-d vectors (GB)",
        labels: ["float32 (flat)", "SQ, 8-bit", "PQ, 64 x 8-bit"],
        values: [409.6, 102.4, 6.4],
      },
    ],
    {
      x: MG,
      y: 1.75,
      w: 7.3,
      h: 4.0,
      barDir: "bar",
      chartColors: [DEEP, MINT, AMBER],
      varyColors: true,
      showValue: true,
      dataLabelPosition: "outEnd",
      dataLabelColor: DEEP,
      dataLabelFontFace: B,
      dataLabelFontSize: 12,
      showLegend: false,
      showTitle: false,
      catAxisLabelColor: MUTED,
      valAxisLabelColor: MUTED,
      catAxisLabelFontFace: B,
      valAxisLabelFontFace: B,
      catAxisLabelFontSize: 12.5,
      valAxisLabelFontSize: 11,
      valGridLine: { color: "E2EAE9", size: 1 },
      catGridLine: { style: "none" },
      valAxisMaxVal: 450,
      valAxisMinVal: 0,
      valAxisMajorUnit: 50,
      barGapWidthPct: 60,
    }
  );
  card(s, { x: 8.25, y: 1.75, w: CW + MG - 8.25, h: 4.0, fill: INK });
  label(s, "What you trade", { x: 8.6, y: 2.0, w: 3.5, h: 0.3, color: AMBER, size: 15 });
  bullets(
    s,
    [
      "SQ: ~4x smaller, small recall cost, cheap to compute.",
      "PQ: ~64x smaller, real recall cost — pay it back with a refine pass over the true vectors.",
      "Refine only works if fetching the true vectors is cheap. See: random access.",
    ],
    { x: 8.6, y: 2.45, w: 3.5, h: 3.0, size: 12.5, color: ICE, lineSpacing: 17, gap: 11 }
  );
  footer(s, "Arithmetic, not a benchmark — quantised payload only, excluding centroids, graph edges, and row ids.");
  s.addNotes(
    "The last bullet is the punchline of the whole talk: aggressive quantisation is only viable if you can cheaply fetch the exact vectors for the top candidates, and that is a storage-format property, not an index property."
  );
}

// ================================================== 15 · tuning knobs
{
  const s = content("Index tradeoffs", "The four knobs that actually move the needle");
  const items = [
    ["num_partitions", "Roughly sqrt(rows). Too few and every probe scans too much; too many and training gets thin."],
    ["num_sub_vectors", "Must divide the dimension. More sub-vectors means better recall and a bigger index."],
    ["nprobes", "The latency dial you tune in production. Raise it until recall plateaus, then stop."],
    ["refine_factor", "Over-fetch by this multiple, then rescore against true vectors. The cheapest recall you can buy."],
  ];
  let y = 1.75;
  items.forEach(([k, d], i) => {
    card(s, { x: MG, y, w: CW, h: 1.02 });
    mono(s, k, { x: MG + 0.35, y: y + 0.33, w: 2.6, h: 0.34, size: 13.5, color: i % 2 ? DEEP : MINT, valign: "middle" });
    body(s, d, { x: MG + 3.3, y: y + 0.24, w: CW - 3.7, h: 0.6, size: 13.5, lineSpacing: 18 });
    y += 1.14;
  });
  card(s, { x: MG, y: 6.3, w: CW, h: 0.6, fill: INK });
  body(
    s,
    "Tune in that order. Changing partitions or sub-vectors means a rebuild; nprobes and refine_factor are per-query.",
    { x: MG + 0.35, y: 6.42, w: CW - 0.7, h: 0.36, size: 12.5, color: ICE, bold: true }
  );
  s.addNotes(
    "Practical advice: fix a recall target first, then find the cheapest configuration that hits it. Teams routinely over-build indexes because they never measured the recall they actually needed."
  );
}

// ============================================ 16 · filtered ANN
{
  const s = content("Filtered search", "Predicate pushdown, and the prefilter question");
  const w = (CW - 0.36) / 2;
  card(s, { x: MG, y: 1.7, w, h: 2.6 });
  label(s, "Postfilter", { x: MG + 0.34, y: 1.94, w: 4, h: 0.32, color: MUTED, size: 17 });
  bullets(
    s,
    [
      "Take top-k from the index, then drop rows that fail the predicate.",
      "Fast, and correct — until the predicate is selective.",
      "Classic symptom: a narrow filter returns two results instead of ten.",
    ],
    { x: MG + 0.34, y: 2.42, w: w - 0.68, h: 1.7, size: 13 }
  );

  card(s, { x: MG + w + 0.36, y: 1.7, w, h: 2.6, fill: INK });
  label(s, "Prefilter", { x: MG + w + 0.7, y: 1.94, w: 4, h: 0.32, color: AMBER, size: 17 });
  bullets(
    s,
    [
      "Evaluate the predicate first, then search only the surviving rows.",
      "Needs a scalar index to be cheap — otherwise it is a scan.",
      "Stable top-k regardless of how narrow the filter is. LanceDB's default.",
    ],
    { x: MG + w + 0.7, y: 2.42, w: w - 0.68, h: 1.7, size: 13, color: ICE }
  );

  label(s, "Which index makes the predicate cheap", { x: MG, y: 4.5, w: 8, h: 0.3, size: 15 });
  const idx = [
    ["BTREE", "high-cardinality columns: timestamps, ids, durations"],
    ["BITMAP", "low-cardinality columns: source, language, label"],
    ["LABEL_LIST", "list columns queried with contains-any / contains-all"],
    ["INVERTED", "full-text search over the text column (BM25)"],
  ];
  let x = MG;
  const cw = (CW - 0.28 * 3) / 4;
  idx.forEach(([k, d], i) => {
    card(s, { x, y: 4.95, w: cw, h: 1.3 });
    mono(s, k, { x: x + 0.26, y: 5.14, w: cw - 0.5, h: 0.28, size: 12.5, color: i % 2 ? DEEP : MINT });
    body(s, d, { x: x + 0.26, y: 5.48, w: cw - 0.5, h: 0.68, size: 12, lineSpacing: 15 });
    x += cw + 0.28;
  });
  s.addNotes(
    "Predicate pushdown is what makes prefiltering viable: the filter is evaluated in the scan, against a scalar index, before any distance is computed. Without pushdown, prefiltering is just a scan with extra steps."
  );
}

// ========================================================= divider: numbers
divider("03", "Benchmarks", "Measure the thing your users wait for — not the thing that is easy to time.");

// ============================================ 17 · methodology
{
  const s = content("Benchmarks", "How to measure so the number survives review");
  const items = [
    ["01", "Report recall with latency, always", "A p50 without a recall@k next to it is not a result. Fix recall, then compare latency."],
    ["02", "Separate cold from warm", "Cold object-store reads and warm page-cache reads are different systems. Publish both."],
    ["03", "Use a real query distribution", "Random vectors from the index are the easiest queries there are. Replay production queries."],
    ["04", "Measure the filtered path", "Unfiltered ANN is the case you never ship. Benchmark at 1%, 10%, and 50% selectivity."],
    ["05", "Include the payload fetch", "Users wait for the clip, not for the distance computation. Time the end-to-end request."],
  ];
  let y = 1.7;
  items.forEach(([n, h, d], i) => {
    card(s, { x: MG, y, w: CW, h: 0.9 });
    chip(s, { x: MG + 0.28, y: y + 0.2, d: 0.5, text: n, fill: i % 2 ? DEEP : MINT, size: 12 });
    label(s, h, { x: MG + 0.96, y: y + 0.14, w: 4.2, h: 0.3, size: 14.5 });
    body(s, d, { x: MG + 5.3, y: y + 0.2, w: CW - 5.7, h: 0.55, size: 13, lineSpacing: 17 });
    y += 1.02;
  });
  footer(s, "Every one of these was learned by publishing a number that did not hold up.");
  s.addNotes(
    "This slide is the honest one. It sets up the results slide: the numbers there come from a specific machine and a specific corpus, and the method matters more than the digits."
  );
}

// ============================================ 18 · results template
{
  const s = content("Benchmarks", "The results table");
  body(
    s,
    "Fill from your own run — hardware, corpus, and model make these numbers yours, not portable.",
    { x: MG, y: 1.58, w: 10, h: 0.34, size: 14 }
  );

  const rows = [
    ["Metric", "IVF-PQ", "IVF-SQ", "HNSW-SQ"],
    ["Index build time", "", "", ""],
    ["Index size on disk", "", "", ""],
    ["Resident memory", "", "", ""],
    ["recall@10 (unfiltered)", "", "", ""],
    ["p50 / p95 latency, warm", "", "", ""],
    ["p50 / p95 latency, cold", "", "", ""],
    ["p95 at 1% selectivity", "", "", ""],
    ["End-to-end with payload", "", "", ""],
  ];
  const colX = [MG, MG + 5.1, MG + 7.6, MG + 10.1];
  const colW = [4.9, 2.4, 2.4, 2.0];
  let y = 2.1;
  rows.forEach((r, ri) => {
    const head = ri === 0;
    card(s, {
      x: MG,
      y,
      w: CW,
      h: head ? 0.44 : 0.47,
      fill: head ? INK : ri % 2 ? "FFFFFF" : TINT,
      flat: true,
    });
    r.forEach((cell, ci) => {
      const txt = head ? cell : ci === 0 ? cell : cell || "—";
      s.addText(txt, {
        x: colX[ci] + 0.3,
        y,
        w: colW[ci] - 0.4,
        h: head ? 0.44 : 0.47,
        fontFace: head ? H : ci === 0 ? B : M,
        fontSize: head ? 12.5 : 12.5,
        bold: head,
        color: head ? "FFFFFF" : ci === 0 ? DEEP : MUTED,
        margin: 0,
        valign: "middle",
      });
    });
    y += head ? 0.5 : 0.5;
  });
  footer(s, "Same corpus, same query set, same box — only the index configuration changes.");
  s.addNotes(
    "SPEAKER: this table is intentionally empty. Run the sweep on the hardware you are presenting from and paste the numbers in — a benchmark borrowed from someone else's cluster is the fastest way to lose a technical audience."
  );
}

// ======================================================== divider: prod
divider("04", "In production", "A working pipeline, and the mistakes that shaped it.");

// ============================================ 19 · case study intro
{
  const s = content("Case study", "video-lance: multimodal search over a video library");
  body(
    s,
    "An open-source pipeline that indexes a directory of videos into a Lance store and searches it. Small enough to read in an afternoon; large enough to hit every pitfall in this talk.",
    { x: MG, y: 1.58, w: 10.6, h: 0.6, size: 14.5, lineSpacing: 20 }
  );

  const tables = [
    ["videos", "one row per file", "duration, fps, codec, size, full transcript, segmentation config"],
    ["segments", "one row per time window", "text, 1024-d text vector, 1152-d visual vector, keyframe JPEG, MP4 clip"],
    ["_metadata", "key / value", "the embedding model identifiers this store was built with"],
  ];
  let y = 2.35;
  tables.forEach(([n, sub, cols], i) => {
    card(s, { x: MG, y, w: CW, h: 1.15, fill: i === 1 ? INK : TINT });
    mono(s, n, {
      x: MG + 0.35,
      y: y + 0.24,
      w: 2.3,
      h: 0.3,
      size: 14,
      color: i === 1 ? AMBER : DEEP,
    });
    body(s, sub, {
      x: MG + 0.35,
      y: y + 0.62,
      w: 2.4,
      h: 0.3,
      size: 12,
      color: i === 1 ? ICE : MUTED,
    });
    body(s, cols, {
      x: MG + 3.1,
      y: y + 0.34,
      w: CW - 3.5,
      h: 0.5,
      size: 13,
      color: i === 1 ? "FFFFFF" : MUTED,
    });
    y += 1.27;
  });
  card(s, { x: MG, y: 6.16, w: CW, h: 0.5, fill: TINT, flat: true });
  body(
    s,
    "Two of those segment columns are blob-encoded: the search result and the video it plays are the same row.",
    { x: MG + 0.35, y: 6.26, w: CW - 0.7, h: 0.32, size: 12.5, color: DEEP, bold: true }
  );
  s.addNotes(
    "Keep this short — it exists to make the next three slides concrete. The repo is video-lance; segments are overlapping time windows with a transcript, a keyframe, and a clip."
  );
}

// ============================================ 20 · pipeline
{
  const s = content("Case study", "Ingest is eight stages, and every one can decline");
  const stages = [
    ["Probe", "ffprobe"],
    ["Transcribe", "Whisper"],
    ["Segment", "windows"],
    ["Clip", "ffmpeg"],
    ["Frame", "keyframe"],
    ["Text\nembed", "e5"],
    ["Vision\nembed", "SigLIP 2"],
    ["Write", "Lance"],
  ];
  const w = (CW - 0.22 * 7) / 8;
  stages.forEach(([n, sub], i) => {
    const x = MG + i * (w + 0.22);
    card(s, { x, y: 1.78, w, h: 1.72, fill: i === 7 ? INK : TINT });
    chip(s, { x: x + w / 2 - 0.22, y: 1.95, d: 0.44, text: String(i + 1), fill: i === 7 ? AMBER : i % 2 ? DEEP : MINT, size: 12, color: i === 7 ? INK : "FFFFFF" });
    body(s, n, {
      x: x + 0.06,
      y: 2.52,
      w: w - 0.12,
      h: 0.62,
      size: 12,
      bold: true,
      align: "center",
      lineSpacing: 15,
      color: i === 7 ? "FFFFFF" : DEEP,
    });
    body(s, sub, {
      x: x + 0.06,
      y: 3.12,
      w: w - 0.12,
      h: 0.28,
      size: 10.5,
      align: "center",
      color: i === 7 ? ICE : MUTED,
    });
  });

  const notes = [
    ["is_ready() gates the chain", "The first stage that is not ready ends the run for that file. Idempotent re-ingest is a skip, not a special case."],
    ["Failures are per-video", "One unreadable file reports a failed result; the batch keeps going."],
    ["Nothing partial is written", "The write stage refuses unless every segment has a clip, a keyframe, and both embeddings."],
  ];
  let y = 3.78;
  notes.forEach(([h, d]) => {
    card(s, { x: MG, y, w: CW, h: 0.88 });
    label(s, h, { x: MG + 0.35, y: y + 0.16, w: 4.1, h: 0.3, size: 14 });
    body(s, d, { x: MG + 4.7, y: y + 0.2, w: CW - 5.1, h: 0.55, size: 13, lineSpacing: 17 });
    y += 1.0;
  });
  s.addNotes(
    "The stage protocol is three members: a name, is_ready, and run. Everything else — skipping, forcing, resuming — falls out of is_ready rather than needing branches in the driver."
  );
}

// ============================================ 21 · search modes
{
  const s = content("Case study", "Three retrieval paths over one table");
  const modes = [
    ["text", "e5 vector search fused with BM25 full-text over the transcript.", MINT],
    ["visual", "SigLIP 2 encodes the query — text or image — into the image space.", DEEP],
    ["multi", "Both rankings, fused with a weight you can move at query time.", "8A5A2B"],
  ];
  let x = MG;
  const w = (CW - 0.36 * 2) / 3;
  modes.forEach(([n, d, c]) => {
    card(s, { x, y: 1.75, w, h: 1.9 });
    mono(s, n, { x: x + 0.3, y: 2.0, w: w - 0.6, h: 0.32, size: 16, color: c });
    body(s, d, { x: x + 0.3, y: 2.48, w: w - 0.6, h: 1.0, size: 13, lineSpacing: 18 });
    x += w + 0.36;
  });

  card(s, { x: MG, y: 3.85, w: 7.4, h: 2.45, fill: INK });
  label(s, "Reciprocal-rank fusion", { x: MG + 0.36, y: 4.08, w: 5, h: 0.3, color: AMBER, size: 15 });
  mono(s, "score(d) = SUM_i  w_i / (k + rank_i(d) + 1)      k = 60", {
    x: MG + 0.36,
    y: 4.48,
    w: 6.7,
    h: 0.32,
    color: "CFE6E4",
    size: 12.5,
  });
  body(
    s,
    "Rank-based, so it fuses scores that are not comparable — cosine similarity and BM25 — without calibrating either. Keep each source's raw contribution on the hit; you will want it when a result looks wrong.",
    { x: MG + 0.36, y: 4.96, w: 6.7, h: 1.1, color: ICE, size: 13, lineSpacing: 18 }
  );

  card(s, { x: 8.2, y: 3.85, w: CW + MG - 8.2, h: 2.45 });
  label(s, "Pitfall #2 — score scales", { x: 8.55, y: 4.08, w: 3.8, h: 0.3, size: 15, color: "8A5A2B" });
  body(
    s,
    "Raw RRF scores sit near 0.01–0.03. Next to a cosine score of 0.82, a perfect hit looks broken to anyone reading the UI.\n\nNormalise fused scores to a comparable range before display, and keep the raw values for debugging.",
    { x: 8.55, y: 4.5, w: 3.8, h: 1.6, size: 12.5, lineSpacing: 17 }
  );
  s.addNotes(
    "The score-scale problem is a support-ticket generator. It is not a ranking bug — the ordering is right — but nobody believes a top result scored 0.028."
  );
}

// ============================================ 22 · pitfalls
{
  const s = content("Production pitfalls", "Six that cost us real time");
  const items = [
    ["Silent model drift", "Same dimensions, different model, corrupted search. Persist the model identifiers in the dataset and refuse to write against a mismatch."],
    ["The training floor", "Vector indexes need rows to train. Below the floor, skip the build and fall back to brute force — do not fail the ingest."],
    ["Status from state, not strings", "Decide \"index exists\" by listing indexes and counting rows, never by matching an exception message that changes between versions."],
    ["Fragmentation", "Many small appends make many small fragments, and scans start paying for it. Compact on a schedule, not after someone complains."],
    ["Unstable row identity", "Deriving an id from a file path means moving the file orphans every row. Content hashes cost more and hurt less."],
    ["Data that does not line up", "Fast seeking snaps to the nearest keyframe, so the clip drifts from the transcript. Accurate seeking costs a re-encode and is worth it."],
  ];
  const w = (CW - 0.36) / 2;
  items.forEach(([h, d], i) => {
    const x = MG + (i % 2) * (w + 0.36);
    const y = 1.72 + Math.floor(i / 2) * 1.58;
    card(s, { x, y, w, h: 1.38, fill: i % 3 === 0 ? INK : TINT });
    label(s, h, {
      x: x + 0.32,
      y: y + 0.18,
      w: w - 0.64,
      h: 0.3,
      size: 14.5,
      color: i % 3 === 0 ? AMBER : DEEP,
    });
    body(s, d, {
      x: x + 0.32,
      y: y + 0.56,
      w: w - 0.64,
      h: 0.72,
      size: 12.5,
      lineSpacing: 16,
      color: i % 3 === 0 ? ICE : MUTED,
    });
  });
  s.addNotes(
    "Pick two or three to tell as stories depending on time. The model-drift one is the scariest: nothing errors, search just quietly gets worse, and you find out from users."
  );
}

// ============================================ 23 · ingestion patterns
{
  const s = content("Ingestion", "Patterns that hold up at volume");
  const items = [
    ["Batch for fragments, not for RAM", "Size writes so fragments land in a healthy range. Tiny commits are the most common self-inflicted wound."],
    ["Write first, index once", "Build indexes after the batch, not per file. Indexing is idempotent — let the pipeline call it every run."],
    ["Make re-ingest a skip", "Store the config that produced each row so an unchanged file costs a lookup instead of a GPU hour."],
    ["Keep failures local", "Per-item error handling, always. A batch that aborts on item 40,000 of 50,000 is a batch you run twice."],
    ["Add columns, do not rewrite tables", "New model, new column, backfill, cut over. Versioning makes this a migration instead of an outage."],
  ];
  let y = 1.72;
  items.forEach(([h, d], i) => {
    card(s, { x: MG, y, w: CW, h: 0.92 });
    chip(s, { x: MG + 0.3, y: y + 0.21, d: 0.5, text: String(i + 1), fill: i % 2 ? DEEP : MINT, size: 12 });
    label(s, h, { x: MG + 0.98, y: y + 0.16, w: 4.6, h: 0.3, size: 14.5 });
    body(s, d, { x: MG + 5.7, y: y + 0.2, w: CW - 6.1, h: 0.6, size: 13, lineSpacing: 17 });
    y += 1.04;
  });
  footer(s, "None of these are exotic. All of them were learned the expensive way.");
  s.addNotes(
    "If the audience takes one thing from this section: indexing should be an idempotent step the pipeline always calls, not a manual operation someone remembers to run."
  );
}

// ============================================ 24 · takeaways
{
  const s = pres.addSlide();
  dark(s);
  motif(s, 10.1, 1.5, 4, 6, { hotCols: [1] });
  s.addText("TAKEAWAYS", {
    x: MG,
    y: 0.85,
    w: 8,
    h: 0.3,
    fontFace: H,
    fontSize: 12,
    bold: true,
    charSpacing: 2.4,
    color: MINT,
    margin: 0,
  });
  s.addText("Four things to leave with", {
    x: MG,
    y: 1.28,
    w: 8.6,
    h: 0.6,
    fontFace: H,
    fontSize: 34,
    bold: true,
    color: "FFFFFF",
    margin: 0,
  });
  const items = [
    ["Storage layout is a retrieval decision", "Random access is what quantised indexes, reranking, and payload fetches all rest on."],
    ["Pick an index by byte budget", "At this scale, resident bytes per vector decides more than recall curves do."],
    ["Filter before you search", "Prefiltering with a scalar index is the difference between ten results and two."],
    ["Version the data, not the pipeline", "Re-embedding should be a new column and a cutover, never a rebuild and an outage."],
  ];
  let y = 2.2;
  items.forEach(([h, d], i) => {
    card(s, { x: MG, y, w: 9.1, h: 0.98, fill: TINT2, flat: true });
    chip(s, { x: MG + 0.3, y: y + 0.24, d: 0.5, text: String(i + 1), fill: i % 2 ? MINT : AMBER, size: 13, color: INK });
    label(s, h, { x: MG + 0.98, y: y + 0.14, w: 4.0, h: 0.3, size: 14.5, color: "FFFFFF" });
    body(s, d, { x: MG + 0.98, y: y + 0.5, w: 7.7, h: 0.4, size: 12.5, color: ICE });
    y += 1.1;
  });
  s.addNotes("Land these four, then move to questions. Do not add a fifth.");
}

// ============================================ 25 · closing
{
  const s = pres.addSlide();
  dark(s);
  motif(s, 9.6, 2.3, 5, 5, { hotCols: [0, 3], cell: 0.2, gap: 0.09 });
  s.addText("Thank you", {
    x: MG,
    y: 2.35,
    w: 8,
    h: 0.9,
    fontFace: H,
    fontSize: 44,
    bold: true,
    color: "FFFFFF",
    margin: 0,
  });
  body(
    s,
    "Questions — especially the ones about the numbers.",
    { x: MG, y: 3.3, w: 7.6, h: 0.4, color: MINT, size: 17, bold: true }
  );
  card(s, { x: MG, y: 4.1, w: 8.3, h: 1.75, fill: TINT2, flat: true });
  label(s, "Justin Miller", { x: MG + 0.4, y: 4.32, w: 5, h: 0.3, color: "FFFFFF", size: 16 });
  body(s, "Senior Software Engineer, LanceDB", {
    x: MG + 0.4,
    y: 4.68,
    w: 5,
    h: 0.28,
    color: ICE,
    size: 13,
  });
  mono(
    s,
    "lance   ·  github.com/lancedb/lance\nlancedb ·  github.com/lancedb/lancedb\ndemo    ·  github.com/justinrmiller/lance-video",
    { x: MG + 0.4, y: 5.06, w: 7.5, h: 0.7, color: "CFE6E4", size: 11.5, lineSpacing: 16 }
  );
  s.addNotes("Leave this up during Q&A.");
}

pres.writeFile({ fileName: process.argv[2] || "lance-multimodal-embeddings.pptx" }).then((f) => console.log("wrote", f));
