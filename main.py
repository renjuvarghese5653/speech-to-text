"""Speech-to-Text service: FastAPI + faster-whisper (open source) + SQL database.

- WebSocket /ws/transcribe : streams 16 kHz mono float32 PCM in, sends text back.
- REST /api/transcriptions : CRUD for saved transcriptions (dashboard).
"""
import asyncio
import io
import json
import os
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

# ---------- Database (PostgreSQL in prod, SQLite fallback for quick local runs) ----------
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./transcripts.db")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class Transcription(Base):
    __tablename__ = "transcriptions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(200), default="Untitled")
    text: Mapped[str] = mapped_column(Text, default="")
    duration_sec: Mapped[float] = mapped_column(Float, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


Base.metadata.create_all(engine)


def get_db():
    with SessionLocal() as db:
        yield db


class TranscriptionIn(BaseModel):
    title: str = "Untitled"
    text: str = ""
    duration_sec: float = 0


class TranscriptionUpdate(BaseModel):
    title: Optional[str] = None
    text: Optional[str] = None


def to_dict(t: Transcription) -> dict:
    return {
        "id": t.id, "title": t.title, "text": t.text, "duration_sec": t.duration_sec,
        "created_at": t.created_at.isoformat() + "Z", "updated_at": t.updated_at.isoformat() + "Z",
    }


# ---------- Speech model ----------
MODEL_SIZE = os.getenv("WHISPER_MODEL", "small")      # tiny / base / small / medium / large-v3
LANG_MODE = os.getenv("LANG_MODE", "auto")            # auto | hi | en
EN_BIAS = float(os.getenv("EN_BIAS", "1.3"))          # >1 favours English when Hindi/English are close
STT_BACKEND = os.getenv("STT_BACKEND", "local")       # local = faster-whisper on this machine | groq = Groq Whisper API
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "whisper-large-v3-turbo")   # or whisper-large-v3 (a bit more accurate)
# Interim results cost extra API calls, and Groq's free tier allows ~20 requests/min, so off for groq.
PARTIALS = os.getenv("PARTIALS", "0" if STT_BACKEND == "groq" else "1") == "1"
BEAM = int(os.getenv("BEAM", "2"))                    # beam size for final text
DEBUG = os.getenv("DEBUG_STT", "1") == "1"
PROMPT = os.getenv("PROMPT") or None                  # optional hint; can leak into output, so off by default

_model = None
# One worker: model calls run one at a time, so partial and final results never fight for the CPU.
EXECUTOR = ThreadPoolExecutor(max_workers=1)

# Whisper tends to invent these on near-silent audio
HALLUCINATIONS = {"thank you.", "thanks for watching!", "thanks for watching.", "you", "bye.", "bye!",
                  "धन्यवाद", "धन्यवाद।", "thank you for watching."}


def get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(
            MODEL_SIZE,
            device=os.getenv("WHISPER_DEVICE", "cpu"),
            compute_type=os.getenv("WHISPER_COMPUTE", "int8"),
            cpu_threads=os.cpu_count() or 4,
        )
    return _model


def detect_probs(audio: np.ndarray) -> dict:
    """Language probabilities for a chunk. Uses transcribe()'s own detection, which works across
    faster-whisper versions; segments are a lazy generator, so nothing is decoded here."""
    _, info = get_model().transcribe(audio, language=None, vad_filter=False,
                                     without_timestamps=True, beam_size=1)
    probs = getattr(info, "all_language_probs", None)
    return dict(probs) if probs else {info.language: info.language_probability}


def pick_language(audio: np.ndarray, prev: Optional[str] = None) -> str:
    """Hindi or English only (Urdu counted as Hindi). Whisper's free-for-all detection often
    returns Urdu/Arabic or Tamil for accented speech."""
    if LANG_MODE in ("hi", "en"):
        return LANG_MODE
    try:
        p = detect_probs(audio)
    except Exception as e:
        print("language detection failed:", repr(e))
        return prev or "en"
    hi = p.get("hi", 0) + p.get("ur", 0)
    en = p.get("en", 0) * EN_BIAS
    lang = "hi" if hi > en else "en"
    if prev and abs(hi - en) < 0.1:   # unclear -> keep the previous choice (avoids flip-flopping)
        lang = prev
    if DEBUG:
        print(f"  lang: hi+ur={hi:.2f} en={p.get('en', 0):.2f} (x{EN_BIAS}) -> {lang}")
    return lang


GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
LANG_NAMES = {"hindi": "hi", "english": "en", "urdu": "ur"}


def to_wav(audio: np.ndarray) -> bytes:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm)
    return bio.getvalue()


def groq_call(wav: bytes, language: Optional[str]):
    """One request to Groq's Whisper endpoint. Returns (text, detected_language_code)."""
    import requests
    data = {"model": GROQ_MODEL, "response_format": "verbose_json", "temperature": "0"}
    if language:
        data["language"] = language
    if PROMPT:
        data["prompt"] = PROMPT
    for _ in range(3):
        r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                          files={"file": ("audio.wav", wav, "audio/wav")}, data=data, timeout=30)
        if r.status_code == 429:  # free-tier rate limit: wait and retry
            time.sleep(min(float(r.headers.get("retry-after", 2)), 5))
            continue
        r.raise_for_status()
        j = r.json()
        det = str(j.get("language", "")).lower()
        return (j.get("text") or "").strip(), LANG_NAMES.get(det, det)
    return "", ""


def groq_transcribe(audio: np.ndarray, lang: Optional[str], prev: Optional[str]):
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < 0.005:
        return "", lang or prev
    wav = to_wav(audio)
    forced = lang or (LANG_MODE if LANG_MODE in ("hi", "en") else None)
    text, detected = groq_call(wav, forced)
    if forced is None and detected not in ("hi", "en"):
        # Accent confusion (Urdu, Tamil...): this app is Hindi/English, so redo it as Hindi.
        text, _ = groq_call(wav, "hi")
        detected = "hi"
    if rms < 0.02 and text.lower() in HALLUCINATIONS:
        text = ""
    if DEBUG:
        print(f"[groq:{forced or detected}] rms={rms:.3f} -> {text}")
    return text, forced or detected


def transcribe_audio(audio: np.ndarray, lang: Optional[str] = None, prev: Optional[str] = None,
                     partial: bool = False):
    """Returns (text, language_used)."""
    if STT_BACKEND == "groq":
        return groq_transcribe(audio, lang, prev)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < 0.005:
        return "", lang or prev
    try:
        lang = lang or pick_language(audio, prev)
        segments, _ = get_model().transcribe(
            audio, language=lang, task="transcribe",
            beam_size=1 if partial else BEAM, temperature=0.0,
            vad_filter=True, without_timestamps=True,
            initial_prompt=PROMPT, condition_on_previous_text=False,
            no_speech_threshold=0.6, compression_ratio_threshold=2.2,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
    except ValueError:
        return "", lang
    if rms < 0.02 and text.lower() in HALLUCINATIONS:
        text = ""
    if DEBUG and not partial:
        print(f"[{lang}] rms={rms:.3f} -> {text}")
    return text, lang


# ---------- App ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    if STT_BACKEND == "groq":
        if not GROQ_API_KEY:
            print("WARNING: STT_BACKEND=groq but GROQ_API_KEY is not set")
    else:
        get_model()  # load at startup so the first sentence isn't slow
    yield


app = FastAPI(title="Speech to Text", lifespan=lifespan)

SR = 16000
MIN_FLUSH = float(os.getenv("MIN_FLUSH_SEC", "1.5" if STT_BACKEND == "groq" else "1.0")) * SR       # don't finalize shorter utterances
MAX_FLUSH = 8 * SR         # force a cut on long monologues
SILENCE_TAIL = int(0.5 * SR)
SILENCE_RMS = 0.012
PARTIAL_EVERY = 1.2 * SR   # new audio needed before the next interim update


def rms_of(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


@app.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket):
    await ws.accept()
    loop = asyncio.get_running_loop()
    buf = np.zeros(0, dtype=np.float32)
    last_lang: Optional[str] = None   # language of the previous utterance
    utt_lang: Optional[str] = None    # language chosen during the current utterance
    epoch = 0                         # bumps on every final, so stale interim results are dropped
    busy = False
    last_partial_at = 0

    async def send(obj):
        try:
            await ws.send_text(json.dumps(obj))
        except Exception:
            pass

    async def partial_job(snapshot: np.ndarray, my_epoch: int):
        nonlocal busy, utt_lang
        try:
            text, lang = await loop.run_in_executor(EXECUTOR, transcribe_audio, snapshot, utt_lang, last_lang, True)
            if my_epoch == epoch and text:
                utt_lang = lang
                await send({"type": "partial", "text": text, "lang": lang})
        except Exception as e:
            print("partial error:", e)
        finally:
            busy = False

    async def flush():
        nonlocal buf, epoch, last_lang, utt_lang, last_partial_at
        chunk, buf = buf, np.zeros(0, dtype=np.float32)
        epoch += 1
        utt_lang, last_partial_at = None, 0
        if len(chunk) < SR * 0.4:
            await send({"type": "partial", "text": ""})
            return
        try:
            text, lang = await loop.run_in_executor(EXECUTOR, transcribe_audio, chunk, None, last_lang, False)
        except Exception as e:
            print("transcribe error:", e)
            return
        last_lang = lang or last_lang
        await send({"type": "final", "text": text, "lang": lang})

    try:
        while True:
            msg = await ws.receive()
            if msg.get("bytes"):
                buf = np.concatenate([buf, np.frombuffer(msg["bytes"], dtype=np.float32)])
                quiet = len(buf) >= SILENCE_TAIL and rms_of(buf[-SILENCE_TAIL:]) < SILENCE_RMS
                if (len(buf) >= MIN_FLUSH and quiet) or len(buf) >= MAX_FLUSH:
                    await flush()
                elif (PARTIALS and not busy and len(buf) >= 1.2 * SR
                      and len(buf) - last_partial_at >= PARTIAL_EVERY and not quiet):
                    busy = True
                    last_partial_at = len(buf)
                    asyncio.create_task(partial_job(buf.copy(), epoch))
            elif msg.get("text") == "stop":
                await flush()
                await send({"type": "done"})
            elif msg.get("type") == "websocket.disconnect":
                break
    except WebSocketDisconnect:
        pass


# ---------- CRUD ----------
@app.get("/api/transcriptions")
def list_all(q: str = "", db: Session = Depends(get_db)):
    stmt = select(Transcription).order_by(Transcription.created_at.desc())
    if q:
        like = f"%{q}%"
        stmt = stmt.where(Transcription.text.ilike(like) | Transcription.title.ilike(like))
    return [to_dict(t) for t in db.scalars(stmt)]


@app.post("/api/transcriptions", status_code=201)
def create(body: TranscriptionIn, db: Session = Depends(get_db)):
    t = Transcription(**body.model_dump())
    db.add(t)
    db.commit()
    return to_dict(t)


@app.get("/api/transcriptions/{tid}")
def read(tid: int, db: Session = Depends(get_db)):
    t = db.get(Transcription, tid)
    if not t:
        raise HTTPException(404, "Transcription not found")
    return to_dict(t)


@app.put("/api/transcriptions/{tid}")
def update(tid: int, body: TranscriptionUpdate, db: Session = Depends(get_db)):
    t = db.get(Transcription, tid)
    if not t:
        raise HTTPException(404, "Transcription not found")
    for k, v in body.model_dump(exclude_none=True).items():
        setattr(t, k, v)
    db.commit()
    return to_dict(t)


@app.delete("/api/transcriptions/{tid}", status_code=204)
def delete(tid: int, db: Session = Depends(get_db)):
    t = db.get(Transcription, tid)
    if not t:
        raise HTTPException(404, "Transcription not found")
    db.delete(t)
    db.commit()


@app.get("/healthz")
def health():
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")