# Talks

## Hundreds of Millions of Multimodal Embeddings

A 29-slide talk on storing and searching very large multimodal embedding corpora with
the Lance columnar format, using this repo as the worked example.

| File | What it is | Build |
|---|---|---|
| `lance-multimodal-embeddings.tex` / `.pdf` | The slide text as a plain document — every slide in deck order, with its speaker note. 11 pages. | `pdflatex lance-multimodal-embeddings.tex` |
| `lance-multimodal-embeddings.pptx` | The presentable deck, generated from `build_deck.js`. | `npm install pptxgenjs && node build_deck.js lance-multimodal-embeddings.pptx` |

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
  dimensions × bytes — and are labelled as such. In the text document they appear as
  the underlying tables.

### LaTeX dependencies

`geometry`, `enumitem`, `titlesec`, `booktabs`, `array`, `xcolor`, `microtype`,
`hyperref`, and `helvet` — i.e. `texlive-latex-recommended` plus
`texlive-latex-extra` and `texlive-fonts-recommended`.
