import os
import tempfile
import threading
import time
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import (
    ALLOWED_AUDIO_EXTENSIONS,
    CLIP_OPTIONS_MAP,
    INDEX_HTML_PATH,
    MAX_UPLOAD_SIZE,
    STATIC_DIR,
)
from services import ASRService, ScamClassifierService

asr_service = ASRService()
classifier_service = ScamClassifierService()
model_lock = threading.Lock()
models_ready_event = threading.Event()
model_load_error: Exception | None = None


def _load_models_background() -> None:
    global model_load_error
    try:
        asr_service.load()
        classifier_service.load()
        print("✅ โหลดระบบพร้อมใช้งาน! (Thonburian Whisper Medium + WangchanBERTa)")
    except Exception as exc:
        model_load_error = exc
        traceback.print_exc()
    finally:
        models_ready_event.set()


def ensure_models_ready() -> None:
    models_ready_event.wait(timeout=180)
    if model_load_error is not None:
        raise RuntimeError(f"โหลดโมเดลไม่สำเร็จ: {model_load_error}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_load_models_background, daemon=True).start()
    yield


app = FastAPI(title="ScamSense TH", lifespan=lifespan)

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class TextRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    models_ready = asr_service.model is not None and classifier_service.model is not None
    return {"status": "ok" if models_ready else "loading", "models_loaded": models_ready}


@app.get("/")
def index():
    if not os.path.isfile(INDEX_HTML_PATH):
        raise HTTPException(status_code=500, detail="ไม่พบไฟล์ templates/index.html")
    return FileResponse(INDEX_HTML_PATH, media_type="text/html")


@app.post("/api/analyze_text")
def api_analyze_text(req: TextRequest):
    transcript = req.text.strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="กรุณากรอกข้อความก่อนวิเคราะห์")

    start = time.time()
    ensure_models_ready()
    with model_lock:
        normal_prob, scam_prob = classifier_service.classify(transcript)

    elapsed = round(time.time() - start, 2)
    return {
        "transcript": transcript,
        "normal_prob": normal_prob,
        "scam_prob": scam_prob,
        "scam_category": classifier_service.detect_category(transcript, scam_prob),
        "elapsed": elapsed,
        "meta": "โหมดข้อความ (Text)",
    }


@app.post("/api/analyze_audio")
def api_analyze_audio(
    clip_option: str = Form("15 วินาที"),
    file: UploadFile = File(...),
):
    start = time.time()

    if clip_option not in CLIP_OPTIONS_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"ตัวเลือกช่วงเวลาไม่ถูกต้อง (รองรับ: {', '.join(CLIP_OPTIONS_MAP.keys())})",
        )
    clip_duration = CLIP_OPTIONS_MAP[clip_option]

    raw_path = None
    try:
        raw_ext = os.path.splitext(file.filename or "audio.webm")[1].lower()
        suffix = raw_ext if raw_ext in ALLOWED_AUDIO_EXTENSIONS else ".webm"
        fd, raw_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)

        uploaded_size = 0
        with open(raw_path, "wb") as f:
            while chunk := file.file.read(1024 * 1024):
                uploaded_size += len(chunk)
                if uploaded_size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="ไฟล์มีขนาดใหญ่เกินกำหนด (จำกัดไม่เกิน 50MB)",
                    )
                f.write(chunk)

        if uploaded_size == 0:
            raise HTTPException(status_code=400, detail="ไฟล์เสียงว่างเปล่า (0 bytes)")

        audio_array = asr_service.preprocess_audio(raw_path, clip_duration)

        ensure_models_ready()
        with model_lock:
            transcript = asr_service.transcribe(audio_array)
            if not transcript:
                return {"empty": True, "elapsed": round(time.time() - start, 2)}
            normal_prob, scam_prob = classifier_service.classify(transcript)

        elapsed = round(time.time() - start, 2)
        return {
            "empty": False,
            "transcript": transcript,
            "normal_prob": normal_prob,
            "scam_prob": scam_prob,
            "scam_category": classifier_service.detect_category(transcript, scam_prob),
            "elapsed": elapsed,
            "meta": f"ช่วงเวลา {clip_option}",
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"เกิดข้อผิดพลาดภายในระบบ: {type(e).__name__}",
        )
    finally:
        if raw_path and os.path.exists(raw_path):
            try:
                os.remove(raw_path)
            except OSError:
                pass
