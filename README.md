# Multilingual Speech & Text Feedback (English + Mandarin/Cantonese)

## Live demo (v1 Streamlit)
https://multilingualfeedbackapp-v1.streamlit.app/

## v2 Full-stack version
See the `v2-fastapi` branch for a FastAPI backend + React frontend implementation.

A lightweight app that analyzes bilingual speech/text for **code-switching** and **fluency**.
Users can paste text or upload short audio clips; the app transcribes speech, detects language segments (EN vs 中文), identifies approximate code-switch points, and produces interpretable metrics + structured JSON output.

## Features
- Text + audio input (audio → transcription via Whisper)
- Segment-level language detection (EN vs 中文)
- Code-switch detection (with mixed-segment refinement for text)
- Fluency metrics (pauses, speaking rate) + **active per-language rates**
- Export results as JSON (pipeline-friendly)

## Demo
- Use **Load sample text** or the built-in sample audio clip in the UI.

## How it works (high level)
1. **Audio**: Whisper → timestamped segments → language label per segment → switch points → fluency metrics
2. **Text**: sentence segmentation → language label per segment → refine mixed ZH/EN segments → switch points

Mandarin vs Cantonese is currently a simple heuristic based on common Cantonese markers (for interpretability).

## Run locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
