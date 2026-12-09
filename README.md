---
title: Bolo Speech to Text
sdk: docker
app_port: 7860
---

---
title: Bolo Speech to Text
sdk: docker
app_port: 7860
---
# Bolo – Real-time multilingual Speech-to-Text

Speak Hindi, English or a mix; words are transcribed live and can be saved, searched, edited and deleted.

**Stack:** FastAPI · faster-whisper (open-source Whisper, self-hosted) · PostgreSQL (SQLite fallback) · vanilla JS.

## How it works
1. Browser captures mic audio (AudioWorklet, 16 kHz mono) and streams it over a WebSocket (`/ws/transcribe`).
2. Server buffers audio and cuts an utterance at a short pause (or 8 s max), then runs faster-whisper with
   language auto-detection, so Hindi/English code-switching works. Text is pushed back immediately.
3. "Save" stores the transcript in the `transcriptions` table. The History panel is a CRUD dashboard
   (`GET/POST/PUT/DELETE /api/transcriptions`, plus search).

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload      # http://localhost:8000 (SQLite by default)
```
Use PostgreSQL: `export DATABASE_URL=postgresql://user:pass@host:5432/db`.
Model size: `export WHISPER_MODEL=base` (faster) or `medium` (more accurate for Hindi).

## Run with Docker + Postgres
```bash
docker compose up --build   # http://localhost:8000
```

## Deploy (Render / Railway / Fly.io / any VM)
- Create a managed PostgreSQL and set `DATABASE_URL`.
- Deploy this repo using the Dockerfile (the app reads `$PORT`). Use >= 2 GB RAM for the `small` model;
  use `WHISPER_MODEL=base` on small instances.
- Mic access requires HTTPS (all of these platforms provide it).

## Limitations / next steps
- Utterance-level (not word-by-word) streaming; interim partial results could be added.
- No auth: add user accounts so each user sees only their own history.
- CPU inference; use a GPU (`WHISPER_DEVICE=cuda`, `WHISPER_COMPUTE=float16`) for lower latency.
