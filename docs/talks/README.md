# Talks

## Hundreds of Millions of Multimodal Embeddings

`lance-multimodal-embeddings.pptx` — 29 slides on storing and searching very large
multimodal embedding corpora with the Lance columnar format, using this repo as the
worked example. Every slide has speaker notes.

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

### Regenerating

```bash
npm install pptxgenjs
node build_deck.js lance-multimodal-embeddings.pptx
```

`build_deck.js` is the whole deck: palette, layout helpers, and one block per slide.
Edit the content arrays rather than the `.pptx` if you want to keep the two in sync.
