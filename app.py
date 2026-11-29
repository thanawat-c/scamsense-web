import os
import glob
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
from contextlib import asynccontextmanager
from typing import Optional

import librosa
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# Paths & Settings
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
INDEX_HTML_PATH = os.path.join(TEMPLATES_DIR, "index.html")
MODEL_PATH = os.path.join(BASE_DIR, "models", "WangchanBERTa")
WHISPER_CT2_PATH = os.path.join(BASE_DIR, "models", "whisper-th-medium-ct2")
REAL_TEST_DIR = os.path.join(BASE_DIR, "real_test")

# Hugging Face Repositories (ดาวน์โหลดอัตโนมัติหากไม่มีโฟลเดอร์ในเครื่อง)
HF_WANGCHANBERTA_REPO = "thanawatcauynukul/scamsense-wangchanberta"
HF_WHISPER_CT2_REPO = "thanawatcauynukul/scamsense-whisper-ct2"

# Whisper decoding settings (ปรับผ่าน env ได้ เช่น WHISPER_BEAM_SIZE=3)
WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "1"))

MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50 MB
ALLOWED_AUDIO_EXTENSIONS = {".m4a", ".wav", ".mp3", ".webm", ".ogg", ".aac", ".flac"}
CLIP_OPTIONS_MAP = {
    "5 วินาที": 5,
    "10 วินาที": 10,
    "15 วินาที": 15,
    "เต็มคลิป": None,
}

# กฎจำแนกประเภทมุกมิจฉาชีพเบื้องต้น (แสดงเสริมเมื่อโมเดลประเมินความเสี่ยง >= 35%)
SCAM_CATEGORY_RULES = [
    (
        "แอบอ้างเจ้าหน้าที่ / คดีความ",
        [
            "ตำรวจ", "สารวัตร", "กองปราบ", "หมายจับ", "ศาล", "คดี",
            "ผิดกฎหมาย", "พัสดุผิดกฎหมาย", "กรมสรรพากร", "สรรพากร",
            "ปปง", "ดีเอสไอ", "dsi", "อัยการ", "ยาเสพติด", "สวมรอย", "ฝ่ายกฎหมาย",
        ],
    ),
    (
        "แอบอ้างธนาคาร / หลอกขอ OTP",
        [
            "otp", "โอทีพี", "รหัสหกหลัก", "รหัสผ่าน", "อายัดบัญชี",
            "บัญชีถูกระงับ", "ธุรกรรมผิดปกติ", "ฝ่ายความปลอดภัย", "ธนาคาร",
            "บัตรเครดิต", "ถูกแฮ็ก", "โอนออก", "ยืนยันตัวตน",
        ],
    ),
    (
        "หลอกถูกรางวัล / เรียกเก็บค่าธรรมเนียม",
        [
            "รางวัล", "เงินสด", "สุ่มเบอร์", "โชคดี", "ค่าธรรมเนียม",
            "รับรางวัล", "สิทธิ์จะถูกยกเลิก",
        ],
    ),
    (
        "หลอกลงทุน / งานออนไลน์",
        [
            "ลงทุน", "กำไร", "ผลตอบแทน", "พาร์ทไทม์", "งานออนไลน์",
            "กดไลก์", "รีวิวสินค้า", "เงินประกัน", "มัดจำ", "แอดไลน์", "ไม่มีความเสี่ยง",
        ],
    ),
    (
        "แอบอ้างคนรู้จัก / ยืมเงินด่วน / ทวงหนี้",
        [
            "ยืมเงิน", "มือถือพัง", "เบอร์เพื่อน", "เรื่องด่วน",
            "ค้างชำระ", "สินเชื่อ", "ติดตามหนี้", "หนี้สิน", "โอนเงิน",
        ],
    ),
]

# Find FFmpeg binary
FFMPEG_BIN = shutil.which("ffmpeg")
if not FFMPEG_BIN:
    try:
        import imageio_ffmpeg
        FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        FFMPEG_BIN = "ffmpeg"

# Device configuration
device = "cuda" if torch.cuda.is_available() else "cpu"

# Global Model References & Thread Lock
asr_model: Optional[WhisperModel] = None
tokenizer: Optional[AutoTokenizer] = None
scam_model: Optional[AutoModelForSequenceClassification] = None
model_lock = threading.Lock()


def load_models():
    global asr_model, tokenizer, scam_model

    # เลือกใช้โฟลเดอร์ในเครื่องถ้ามี หากไม่มีจะดาวน์โหลดจาก Hugging Face Hub อัตโนมัติ
    whisper_source = WHISPER_CT2_PATH if os.path.isdir(WHISPER_CT2_PATH) else HF_WHISPER_CT2_REPO
    scam_source = MODEL_PATH if os.path.isdir(MODEL_PATH) else HF_WANGCHANBERTA_REPO

    print(f"กำลังโหลด Thonburian Whisper Medium (faster-whisper int8) จาก: {whisper_source} ...")
    asr_model = WhisperModel(whisper_source, device="cpu", compute_type="int8")

    print(f"กำลังโหลด WangchanBERTa จาก: {scam_source} บนอุปกรณ์: {device} ...")
    tokenizer = AutoTokenizer.from_pretrained("airesearch/wangchanberta-base-att-spm-uncased")
    scam_model = AutoModelForSequenceClassification.from_pretrained(scam_source).to(device)
    scam_model.eval()

    print("✅ โหลดระบบพร้อมใช้งาน! (Thonburian Whisper Medium + WangchanBERTa)")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield


app = FastAPI(title="ScamSense TH", lifespan=lifespan)


class TextRequest(BaseModel):
    text: str


def get_example_files():
    if not os.path.isdir(REAL_TEST_DIR):
        return []
    all_audio = sorted([
        f for f in glob.glob(os.path.join(REAL_TEST_DIR, "*"))
        if os.path.splitext(f)[1].lower() in ALLOWED_AUDIO_EXTENSIONS
    ])
    scam = [f for f in all_audio if "label1" in os.path.basename(f)][:2]
    normal = [f for f in all_audio if "label0" in os.path.basename(f)][:2]
    selected = scam + normal if (scam or normal) else all_audio[:4]
    items = []
    for path in selected:
        fname = os.path.basename(path)
        tag = (
            "ตัวอย่างสายมิจฉาชีพ"
            if "label1" in fname
            else ("ตัวอย่างสายปกติ" if "label0" in fname else "ไฟล์ทดสอบ")
        )
        items.append({"filename": fname, "tag": tag})
    return items


def classify_transcript(transcript: str):
    if tokenizer is None or scam_model is None:
        raise RuntimeError("โมเดลยังไม่ถูกโหลด กรุณารอระบบเริ่มต้นสักครู่")

    # ใช้ max_length 416 เพื่อรองรับเนื้อหาบทสนทนาภาษาไทยได้อย่างครบถ้วน
    inputs = tokenizer(transcript, return_tensors="pt", truncation=True, max_length=416).to(device)
    with torch.no_grad():
        logits = scam_model(**inputs).logits
        probs = F.softmax(logits, dim=-1).squeeze().cpu().tolist()
    normal_prob = round(float(probs[0]) * 100.0, 2)
    scam_prob = round(float(probs[1]) * 100.0, 2)
    return normal_prob, scam_prob


def detect_scam_category(transcript: str, scam_prob: float) -> Optional[str]:
    if scam_prob < 35.0:
        return None
    lower_text = transcript.lower()
    best_cat = None
    best_hits = 0
    for category, keywords in SCAM_CATEGORY_RULES:
        hits = sum(1 for kw in keywords if kw.lower() in lower_text)
        if hits > best_hits:
            best_hits = hits
            best_cat = category
    return best_cat or "พฤติกรรมเข้าข่ายหลอกลวงทั่วไป"


# ==========================================
# Routes
# ==========================================
@app.get("/")
def index():
    if not os.path.isfile(INDEX_HTML_PATH):
        raise HTTPException(status_code=500, detail="ไม่พบไฟล์ templates/index.html")
    return FileResponse(INDEX_HTML_PATH, media_type="text/html")


@app.get("/api/examples")
def api_examples():
    return {"examples": get_example_files()}


@app.get("/api/example_audio/{filename}")
def api_example_audio(filename: str):
    safe_name = os.path.basename(filename)
    ext = os.path.splitext(safe_name)[1].lower()

    # ตรวจสอบความปลอดภัยและนามสกุลไฟล์
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(status_code=400, detail="รูปแบบไฟล์ไม่ได้รับอนุญาต")

    full_path = os.path.join(REAL_TEST_DIR, safe_name)
    if not os.path.isfile(full_path):
        raise HTTPException(status_code=404, detail="ไม่พบไฟล์ตัวอย่าง")
    return FileResponse(full_path)


@app.post("/api/analyze_text")
def api_analyze_text(req: TextRequest):
    transcript = req.text.strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="กรุณากรอกข้อความก่อนวิเคราะห์")
    start = time.time()
    with model_lock:
        normal_prob, scam_prob = classify_transcript(transcript)
    elapsed = round(time.time() - start, 2)
    return {
        "transcript": transcript,
        "normal_prob": normal_prob,
        "scam_prob": scam_prob,
        "scam_category": detect_scam_category(transcript, scam_prob),
        "elapsed": elapsed,
        "meta": "โหมดข้อความ (Text)",
    }


@app.post("/api/analyze_audio")
def api_analyze_audio(
    clip_option: str = Form("15 วินาที"),
    example_name: str = Form(""),
    file: UploadFile = File(None),
):
    start = time.time()
    tmp_files = []

    # ตรวจสอบตัวเลือกช่วงเวลา
    if clip_option not in CLIP_OPTIONS_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"ตัวเลือกช่วงเวลาไม่ถูกต้อง (รองรับ: {', '.join(CLIP_OPTIONS_MAP.keys())})",
        )
    clip_duration = CLIP_OPTIONS_MAP[clip_option]

    try:
        if file is not None:
            raw_ext = os.path.splitext(file.filename or "audio.webm")[1].lower()
            suffix = raw_ext if raw_ext in ALLOWED_AUDIO_EXTENSIONS else ".webm"
            fd, raw_path = tempfile.mkstemp(suffix=suffix)
            os.close(fd)
            # ป้องกัน file leak: เก็บเข้าลิสต์ทันทีที่สร้าง
            tmp_files.append(raw_path)

            # สตรีมเขียนไฟล์เป็นชิ้นๆ เพื่อควบคุมการใช้ RAM และจำกัดขนาดไฟล์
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

        elif example_name:
            safe_name = os.path.basename(example_name)
            ext = os.path.splitext(safe_name)[1].lower()
            if ext not in ALLOWED_AUDIO_EXTENSIONS:
                raise HTTPException(status_code=400, detail="รูปแบบไฟล์ไม่ได้รับอนุญาต")
            raw_path = os.path.join(REAL_TEST_DIR, safe_name)
            if not os.path.isfile(raw_path):
                raise HTTPException(status_code=404, detail="ไม่พบไฟล์ตัวอย่างที่เลือก")
        else:
            raise HTTPException(
                status_code=400,
                detail="กรุณาอัปโหลดไฟล์ บันทึกเสียง หรือเลือกไฟล์ตัวอย่าง",
            )

        fd_wav, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd_wav)
        tmp_files.append(wav_path)

        # ตัดเสียงด้วย FFmpeg ตั้งแต่ขั้นตอนแปลงไฟล์ ช่วยประหยัดเวลาและ RAM มหาศาล
        ffmpeg_cmd = [FFMPEG_BIN, "-y"]
        if clip_duration is not None:
            ffmpeg_cmd.extend(["-t", str(clip_duration)])
        ffmpeg_cmd.extend(["-i", raw_path, "-ar", "16000", "-ac", "1", wav_path])

        try:
            proc = subprocess.run(
                ffmpeg_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
        except subprocess.TimeoutExpired:
            raise HTTPException(
                status_code=408,
                detail="การแปลงไฟล์เสียงใช้เวลานานเกินกำหนด กรุณาลองไฟล์ที่สั้นลง",
            )
        except FileNotFoundError:
            raise HTTPException(
                status_code=400,
                detail="ไม่พบโปรแกรม ffmpeg กรุณารันคำสั่ง pip install imageio-ffmpeg ใน Terminal ก่อนครับ",
            )

        if proc.returncode != 0:
            raise HTTPException(
                status_code=400,
                detail="ไม่สามารถแปลงไฟล์เสียงนี้ได้ กรุณาลองไฟล์อื่น",
            )

        y, sr = librosa.load(wav_path, sr=16000)
        if len(y) == 0:
            raise HTTPException(status_code=400, detail="ไฟล์เสียงไม่มีข้อมูล")

        y = librosa.util.normalize(y).astype("float32")

        if asr_model is None:
            raise RuntimeError("โมเดล ASR ยังไม่พร้อมใช้งาน กรุณารอสักครู่")

        with model_lock:
            segments, _ = asr_model.transcribe(
                y,
                language="th",
                beam_size=WHISPER_BEAM_SIZE,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            transcript = "".join(seg.text for seg in segments).strip()
            if not transcript:
                return {"empty": True, "elapsed": round(time.time() - start, 2)}
            normal_prob, scam_prob = classify_transcript(transcript)

        elapsed = round(time.time() - start, 2)
        return {
            "empty": False,
            "transcript": transcript,
            "normal_prob": normal_prob,
            "scam_prob": scam_prob,
            "scam_category": detect_scam_category(transcript, scam_prob),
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
        for p in tmp_files:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
