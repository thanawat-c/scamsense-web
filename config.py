import os
import shutil

# ==========================================
# Directory Paths
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")
INDEX_HTML_PATH = os.path.join(TEMPLATES_DIR, "index.html")
MODEL_PATH = os.path.join(BASE_DIR, "models", "WangchanBERTa")
WHISPER_CT2_PATH = os.path.join(BASE_DIR, "models", "whisper-th-medium-ct2")
REAL_TEST_DIR = os.path.join(BASE_DIR, "real_test")

# ==========================================
# Model & Hugging Face Configuration
# ==========================================
HF_WANGCHANBERTA_REPO = "thanawatcauynukul/scamsense-wangchanberta"
HF_WHISPER_CT2_REPO = "thanawatcauynukul/scamsense-whisper-ct2"
TOKENIZER_REPO = "airesearch/wangchanberta-base-att-spm-uncased"

WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "1"))
CLASSIFIER_MAX_LENGTH = 416

# ==========================================
# Audio Upload & Processing Settings
# ==========================================
MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50 MB
FFMPEG_TIMEOUT_SECONDS = 60
ALLOWED_AUDIO_EXTENSIONS = {".m4a", ".wav", ".mp3", ".webm", ".ogg", ".aac", ".flac"}
CLIP_OPTIONS_MAP = {
    "5 วินาที": 5,
    "10 วินาที": 10,
    "15 วินาที": 15,
    "เต็มคลิป": None,
}


def resolve_ffmpeg_bin() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


FFMPEG_BIN = resolve_ffmpeg_bin()

# ==========================================
# Scam Pattern Category Rules (Risk >= 35%)
# ==========================================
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
