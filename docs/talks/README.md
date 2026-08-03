# Talks

## Hundreds of Millions of Multimodal Embeddings

29 slides on storing and searching very large multimodal embedding corpora with the
Lance columnar format, using this repo as the worked example. Every slide has speaker
notes.

Two builds of the same deck:

| File | Source | Build |
|---|---|---|
| `lance-multimodal-embeddings.pdf` | `lance-multimodal-embeddings.tex` (Beamer) | `pdflatex lance-multimodal-embeddings.tex` |
| `lance-multimodal-embeddings.pptx` | `build_deck.js` (pptxgenjs) | `npm install pptxgenjs && node build_deck.js lance-multimodal-embeddings.pptx` |

Structure:

| Slides | Section |
|---|---|
| 1–6 | The workload, and what breaks in a vector-DB + object-store + relational-DB stack |
| 7–13 | The format: pages vs row groups, adaptive structural encodings, vectors, blob columns, versioning |
| 14–18 | Index tradeoffs (IVF-PQ vs HNSW, quantisation budgets, tuning knobs) and filtered search |
| 19–21 | Benchmarks: methodology, and the results table |
| 22–29 | `video-lance` as a case study, production pitfalls, ingestion patterns, takeaways |

### Two things to fill in before presenting

- **The results table (slide 21) is deliberately empty.** Run the index sweep on the
  hardware you are presenting from and paste in your own numbers.
- The two charts (slides 4 and 16) are **arithmetic, not benchmarks** — vector count ×
  dimensions × bytes — and are labelled as such on the slide.

### Speaker notes

The LaTeX build hides notes by default. To get interleaved note pages:

```bash
pdflatex -jobname deck-notes "\def\WITHNOTES{}\input{lance-multimodal-embeddings.tex}"
```

In the PowerPoint build the notes are already in the notes pane of each slide.

### LaTeX dependencies

`beamer`, `tcolorbox` (skins + raster), `pgfplots`, `helvet`, `array`, `etoolbox`,
`xcolor` with the `table` option — i.e. `texlive-latex-recommended`,
`texlive-latex-extra`, `texlive-pictures`, `texlive-fonts-recommended`.

### Editing

Each slide is one block in the source, in deck order, with the palette and the layout
helpers (`\card`, `\rowcard`, `\chip`, `\motif`) at the top. Edit the source rather
than the built file; the two builds are independent, so a content change needs making
in both if you want them to stay in sync.
