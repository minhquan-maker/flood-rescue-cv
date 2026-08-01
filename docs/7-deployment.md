# 7 — Deployment: How the App is Deployed

> From local development to live demo on Hugging Face Spaces.

---

## Primary: Hugging Face Spaces

The live demo is deployed on Hugging Face Spaces:

**URL**: https://minhquan2512.huggingface.co/spaces/aquaguard-drone-cv

### How It Works

The HF Space is a separate git clone in `aquaguard-drone-cv/`. Files are synced manually:

```bash
# After editing app/ locally
cp app/app.py aquaguard-drone-cv/
cp app/custom.css aquaguard-drone-cv/
cp app/requirements.txt aquaguard-drone-cv/

cd aquaguard-drone-cv
git add .
git commit -m "Update app"
git push
```

HF Spaces auto-builds and deploys on push.

### Model Weights on HF Spaces

**Binary weights cannot be committed** to the HF Space repo. Instead, `get_model_path()` in `app.py` auto-downloads base weights from Ultralytics GitHub releases on cold start:

1. Check `app/weights/<variant>.pt` → exists locally?
2. If not, download from `https://github.com/ultralytics/assets/releases/`
3. Save to `app/weights/`

Fine-tuned weights (from `experiments/`) need to be uploaded manually if you want them on HF.

### Gradio Version Differences

| Environment | Gradio Version | Notes |
|-------------|---------------|-------|
| Local venv | 5.35.0 | `theme=` goes in `app.launch()` |
| HF Spaces | 6.19.0 | `theme=` goes in `app.launch()` (NOT `Blocks()`) |

Key compatibility rules:
- **Never use `css_paths=`** — removed in Gradio 5.x
- **Never put `theme=` in `gr.Blocks()`** — deprecated in Gradio 6.x
- CSS loaded at module load: `CUSTOM_CSS = open("custom.css").read()`
- Passed to `app.launch(theme=theme, css=CUSTOM_CSS)`

## Theme System

The app uses a custom Gradio theme:

- Base: `Default()` from `gradio.themes`
- Primary color: Electric cyan (`#0096c7`) via custom `colors.Color`
- Fonts: Plus Jakarta Sans (UI) + IBM Plex Mono (code)
- Dark mode: CSS variable overrides in `custom.css` via `.gradio-container.dark` block

## App Architecture

Single-file Gradio app (`app/app.py`, ~734 lines):

### Tabs
1. **Image** — upload image → detection → annotated image + summary
2. **Video** — upload video → frame-by-frame detection → annotated video + summary
3. **About** — project information (static HTML)

### Key Components
- `get_model_path(variant)` — model loading with auto-download
- `costum_bounding_box()` — custom bounding box drawing (typo preserved intentionally)
- `CLASS_REMAP` — maps source class names to AquaGuard labels
- `build_summary_html()` — detection summary panel (uses Gradio CSS variables)
- `AG_CLASSES` / `AG_CYAN` / `theme` — theming constants

### Dark Mode
- CSS variable overrides set via `theme.set(body_background_fill_dark=...)`
- Comprehensive `.gradio-container.dark` CSS block in `custom.css` for `.ag-*` elements
- Responds to system preference

## Legacy: Vercel (Removed)

Vercel deployment was previously configured but is no longer active:
- `vercel.json` and `.vercelignore` have been removed
- The project uses HF Spaces as the primary deployment platform
- If Vercel deployment is needed in the future, a new configuration would need to be created

## Running Locally

```bash
./venv/bin/python app/app.py
# Opens http://localhost:7860
```

First run will download base model weights (~5–50 MB depending on variant).
