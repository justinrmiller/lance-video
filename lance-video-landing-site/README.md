# lance-video landing site

The one-page website for `lance-video`, published at
<https://www.justinrmiller.com/lance-video/>. Plain HTML, CSS, and JavaScript:
no build step, no external dependencies, no third-party fonts or trackers.

## Files

| File | What it is |
|---|---|
| `index.html` | The page. Works cleanly with JavaScript disabled. |
| `styles.css` | Light and dark palettes following the `joust` / LanceDB family design system. |
| `theme.js` | Loaded synchronously in `<head>` so a saved or `?theme=` choice applies before first paint and swaps light/dark UI screenshots. |
| `main.js` | CLI syntax colouring, hero typing bar, theme picker, Workflow/Storage switcher, interactive 6-step walkthrough, and copy-to-clipboard buttons. |
| `make_assets.py` | PEP 723 script that builds `assets/` from `docs/screenshots/*.png`. |
| `assets/` | Generated; don't edit by hand. WebP UI screenshots (dark & light), SVG/PNG icons, and the 1200×630 `og-image.png`. |

## Preview locally

```sh
python3 -m http.server 8000 --directory lance-video-landing-site
# open http://localhost:8000
```

Append `?theme=dark` or `?theme=light` to preview either theme without changing
your saved preference.

## Keeping assets in sync

Whenever the screenshots in `docs/screenshots/` change, regenerate `assets/`:

```sh
uv run lance-video-landing-site/make_assets.py
```

## Publishing

`.github/workflows/pages.yml` publishes `lance-video-landing-site/` to GitHub
Pages on pushes to `main` touching this directory or `pages.yml`, and supports
manual runs via **Actions → Landing site → Run workflow**.

- **One-time setup:** Settings → Pages → Source: **GitHub Actions**.
- **CI:** pushes to `main` that only touch `lance-video-landing-site/**`,
  `docs/screenshots/**`, or `.github/workflows/pages.yml` skip the Python CI
  (`paths-ignore` in `ci.yml`). Pull requests still run everything, including
  `ruff` on `make_assets.py`.
