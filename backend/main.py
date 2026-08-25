"""
Khmer Speech-to-Text — backend starter (FastAPI)

What this does
--------------
POST /api/transcribe   multipart audio file -> segmented Khmer transcript
GET  /health           liveness probe

Pipeline
--------
1. save upload
2. ffmpeg -> 16 kHz mono WAV (the format every ASR engine wants)
3. send to an ASR provider that actually supports Khmer
4. normalize the Khmer text (Unicode order, stray ZWSP, spacing)
5. optional LLM correction pass for low-quality audio
6. return segments with timestamps

Run
---
    pip install -r requirements.txt
    export ASR_PROVIDER=elevenlabs
    export ELEVENLABS_API_KEY=...
    uvicorn main:app --reload --port 8000

NOTE: plain OpenAI Whisper is intentionally NOT a provider here. Its
out-of-the-box word error rate on Khmer is close to unusable; use a
provider with real Khmer support, or your own fine-tuned checkpoint.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ASR_PROVIDER = os.getenv("ASR_PROVIDER", "elevenlabs")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ASSEMBLYAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY", "")
GLADIA_API_KEY = os.getenv("GLADIA_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "512"))

app = FastAPI(title="Khmer Speech-to-Text API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


class Segment(BaseModel):
    start: float
    end: float
    speaker: int = 1
    text: str
    confidence: float | None = None


class TranscriptResponse(BaseModel):
    language: str = "km"
    duration: float
    provider: str
    segments: list[Segment]


# --------------------------------------------------------------------------
# 1-2. audio preparation
# --------------------------------------------------------------------------
def to_wav16k(src: Path, denoise: bool = True) -> Path:
    """Normalize any input to 16 kHz mono WAV, loudness-normalized.

    `afftdn` is a cheap spectral denoiser. For serious noise reduction swap in
    DeepFilterNet (`pip install deepfilternet`) as a separate step.
    """
    dst = src.with_suffix(".16k.wav")
    filters = ["loudnorm=I=-16:TP=-1.5:LRA=11"]
    if denoise:
        filters.insert(0, "afftdn=nf=-25")
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-vn", "-ac", "1", "-ar", "16000",
        "-af", ",".join(filters),
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise HTTPException(400, f"ffmpeg failed: {proc.stderr[:400]}")
    return dst


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True,
    ).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


# --------------------------------------------------------------------------
# 3. ASR providers
# --------------------------------------------------------------------------
async def asr_elevenlabs(wav: Path) -> list[Segment]:
    if not ELEVENLABS_API_KEY:
        raise HTTPException(500, "ELEVENLABS_API_KEY is not set")
    async with httpx.AsyncClient(timeout=1800) as client:
        with wav.open("rb") as fh:
            r = await client.post(
                "https://api.elevenlabs.io/v1/speech-to-text",
                headers={"xi-api-key": ELEVENLABS_API_KEY},
                data={
                    "model_id": "scribe_v1",
                    "language_code": "khm",
                    "diarize": "true",
                    "timestamps_granularity": "word",
                },
                files={"file": (wav.name, fh, "audio/wav")},
            )
    if r.status_code >= 300:
        raise HTTPException(502, f"ElevenLabs error {r.status_code}: {r.text[:300]}")
    return group_words(r.json().get("words", []))


async def asr_assemblyai(wav: Path) -> list[Segment]:
    if not ASSEMBLYAI_API_KEY:
        raise HTTPException(500, "ASSEMBLYAI_API_KEY is not set")
    headers = {"authorization": ASSEMBLYAI_API_KEY}
    async with httpx.AsyncClient(timeout=1800) as client:
        up = await client.post(
            "https://api.assemblyai.com/v2/upload",
            headers=headers, content=wav.read_bytes(),
        )
        audio_url = up.json()["upload_url"]

        job = await client.post(
            "https://api.assemblyai.com/v2/transcript",
            headers=headers,
            json={"audio_url": audio_url, "language_code": "km",
                  "speaker_labels": True},
        )
        job_id = job.json()["id"]

        import asyncio
        while True:
            await asyncio.sleep(3)
            st = (await client.get(
                "https://api.assemblyai.com/v2/transcript/" + job_id,
                headers=headers)).json()
            if st["status"] == "completed":
                break
            if st["status"] == "error":
                raise HTTPException(502, st.get("error", "AssemblyAI failed"))

    speakers: dict[str, int] = {}
    segments: list[Segment] = []
    for utt in st.get("utterances") or []:
        label = utt.get("speaker", "A")
        speakers.setdefault(label, len(speakers) + 1)
        segments.append(Segment(
            start=utt["start"] / 1000,
            end=utt["end"] / 1000,
            speaker=speakers[label],
            text=utt["text"],
            confidence=utt.get("confidence"),
        ))
    return segments


def group_words(words: list[dict[str, Any]], max_gap: float = 0.7,
                max_len: float = 12.0) -> list[Segment]:
    """Turn word-level output into readable segments.

    Khmer has no spaces between words, so we cannot split on whitespace the way
    English pipelines do. We split on silence gaps and a max segment length.
    """
    segments: list[Segment] = []
    cur: list[dict[str, Any]] = []

    def flush() -> None:
        if not cur:
            return
        confs = [w["logprob"] for w in cur if "logprob" in w]
        segments.append(Segment(
            start=round(cur[0]["start"], 2),
            end=round(cur[-1]["end"], 2),
            speaker=int(str(cur[0].get("speaker_id", "1")).strip("speaker_") or 1),
            text="".join(w.get("text", "") for w in cur).strip(),
            confidence=round(sum(confs) / len(confs), 3) if confs else None,
        ))
        cur.clear()

    for w in words:
        if w.get("type") == "spacing":
            if cur:
                cur.append(w)
            continue
        if cur:
            gap = w["start"] - cur[-1]["end"]
            span = w["end"] - cur[0]["start"]
            if gap > max_gap or span > max_len:
                flush()
        cur.append(w)
    flush()
    return segments


# --------------------------------------------------------------------------
# 4. Khmer text normalization
# --------------------------------------------------------------------------
ZWSP = "\u200b"
KHMER_RANGE = re.compile(r"[\u1780-\u17ff]")


def normalize_khmer(text: str) -> str:
    """Make Khmer output consistent and searchable.

    - NFC so identical-looking strings compare equal
    - collapse duplicated / stray zero-width spaces
    - single space around Latin and digits, none before Khmer punctuation
    """
    text = unicodedata.normalize("NFC", text)
    text = re.sub(f"{ZWSP}{{2,}}", ZWSP, text)
    text = re.sub(rf"{ZWSP}(?=[\s។៕,.!?])", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([។៕])", r"\1", text)
    return text.strip()


def khmer_ratio(text: str) -> float:
    letters = [c for c in text if not c.isspace()]
    if not letters:
        return 0.0
    return len(KHMER_RANGE.findall(text)) / len(letters)


# --------------------------------------------------------------------------
# 5. optional LLM correction pass
# --------------------------------------------------------------------------
CORRECTION_PROMPT = (
    "អ្នកជាអ្នកកែអក្រាវិរុទ្ធភាសាខ្មែរ។ ខាងក្រោមនេះជាអក្សរពីម៉ូដែលស្តាប់សំឡេង។ "
    "សូមកែអក្ខរាវិរុទ្ធ ការដាក់ស្រៈ-ជើងអក្សរ និងពាក្យសូរដូចគ្នាដោយពិចារណាបរិបទ។ "
    "ហាមមិនបន្ថែម ឬកាត់ខ្លឹមសារ ឬបកប្រែ។ ប្រគល់មកតែអក្សរដែលកែរួចប៉ុណ្ណោះ។"
)


async def llm_correct(segments: list[Segment]) -> list[Segment]:
    if not OPENAI_API_KEY or not segments:
        return segments
    batch_size = 30
    for start_idx in range(0, len(segments), batch_size):
        batch = segments[start_idx : start_idx + batch_size]
        numbered = "\n".join(f"{start_idx + i}. {s.text}" for i, s in enumerate(batch))
        try:
            async with httpx.AsyncClient(timeout=300) as client:
                r = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                    json={
                        "model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
                        "temperature": 0,
                        "messages": [
                            {"role": "system", "content": CORRECTION_PROMPT},
                            {"role": "user", "content": numbered},
                        ],
                    },
                )
            if r.status_code < 300:
                fixed: dict[int, str] = {}
                for line in r.json()["choices"][0]["message"]["content"].splitlines():
                    m = re.match(r"\s*(\d+)\.\s*(.+)", line)
                    if m:
                        fixed[int(m.group(1))] = m.group(2).strip()
                for i, seg in enumerate(batch):
                    idx = start_idx + i
                    if idx in fixed and khmer_ratio(fixed[idx]) > 0.4:
                        seg.text = fixed[idx]
        except Exception:
            pass  # correction is best-effort
    return segments


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------
@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "provider": ASR_PROVIDER,
            "ffmpeg": "yes" if shutil.which("ffmpeg") else "missing"}


@app.post("/api/transcribe", response_model=TranscriptResponse)
async def transcribe(
    file: UploadFile = File(...),
    denoise: bool = True,
    correct: bool = True,
) -> TranscriptResponse:
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / (file.filename or "upload")
        size = 0
        with raw.open("wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_MB << 20:
                    raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB")
                out.write(chunk)

        wav = to_wav16k(raw, denoise=denoise)
        duration = probe_duration(wav)

        if ASR_PROVIDER == "elevenlabs":
            segments = await asr_elevenlabs(wav)
        elif ASR_PROVIDER == "assemblyai":
            segments = await asr_assemblyai(wav)
        else:
            raise HTTPException(500, f"Unknown ASR_PROVIDER: {ASR_PROVIDER}")

    for seg in segments:
        seg.text = normalize_khmer(seg.text)
    segments = [s for s in segments if s.text]

    if correct:
        segments = await llm_correct(segments)

    return TranscriptResponse(
        duration=round(duration, 2),
        provider=ASR_PROVIDER,
        segments=segments,
    )
