# ScamSense TH

ระบบคัดกรองและประเมินความเสี่ยงสายสนทนาภาษาไทย (5–15 วินาทีแรก) ด้วย AI:
- **Speech-to-Text (ASR):** Thonburian Whisper Medium (แปลงเป็นโมเดล CTranslate2 int8 เพื่อความเร็วและการใช้ทรัพยากรที่ต่ำ)
- **Scam Classification:** WangchanBERTa (Fine-tuned สำหรับจำแนกสายมิจฉาชีพภาษาไทย)
- **Web Interface:** FastAPI + TailwindCSS (รองรับทั้งการอัปโหลดไฟล์, อัดเสียงสดผ่านไมโครโฟน, และโหมดทดสอบด้วยข้อความ)

---

## โครงสร้างโปรเจกต์

```text
scamsense-web/
├── app.py                  # FastAPI entry point และ API routes
├── config.py               # การตั้งค่าพาธ, โมเดล, และกฎหมวดหมู่มิจฉาชีพ
├── services/
│   ├── asr.py              # บริการแปลง/ตัดเสียงด้วย FFmpeg และถอดเสียงด้วย Whisper
│   └── classifier.py       # บริการจำแนกข้อความด้วย WangchanBERTa และระบุประเภทมุก
├── static/
│   ├── app.js              # Frontend JavaScript
│   └── styles.css          # Custom CSS
├── templates/
│   └── index.html          # หน้าเว็บหลัก (TailwindCSS)
├── evaluate.py             # สคริปต์วัดผล Benchmark บนชุดทดสอบเสียงจริง
├── models/                 # (Optional) แคชโมเดลในเครื่อง หากไม่มีจะดึงจาก Hugging Face อัตโนมัติ
├── real_test/              # ชุดไฟล์เสียงทดสอบจริง 60 คลิป (.m4a)
├── requirements.txt        # Python Dependencies
├── .gitignore
└── README.md
```

---

## โมเดล AI ที่ใช้งาน (Hosted on Hugging Face Hub)
โมเดลทั้งหมดถูกโฮสต์ไว้บน Hugging Face Hub เมื่อรันระบบครั้งแรก โมเดลจะถูกดาวน์โหลดและบันทึกแคชไว้ในเครื่องให้อัตโนมัติ:
- **Scam Classifier:** [`thanawatcauynukul/scamsense-wangchanberta`](https://huggingface.co/thanawatcauynukul/scamsense-wangchanberta) (WangchanBERTa Sequence Classification)
- **Speech-to-Text (ASR):** [`thanawatcauynukul/scamsense-whisper-ct2`](https://huggingface.co/thanawatcauynukul/scamsense-whisper-ct2) (Thonburian Whisper Medium int8 CTranslate2)

---

## การติดตั้งและการใช้งาน

### 1. ติดตั้ง Dependencies
แนะนำให้สร้างและใช้งาน Virtual Environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **หมายเหตุ:** หากระบบไม่มีโปรแกรม `ffmpeg` ตัวแพ็กเกจ `imageio-ffmpeg` ที่ติดตั้งผ่าน `requirements.txt` จะถูกนำมาใช้โดยอัตโนมัติ

### 2. รันเซิร์ฟเวอร์

```bash
uvicorn app:app --reload --port 8000
```

เปิดเว็บเบราว์เซอร์ไปที่: [http://localhost:8000](http://localhost:8000)

### 3. วัดผลความแม่นยำบนชุดทดสอบเสียงจริง (`real_test`)

```bash
python evaluate.py --windows 5,10,15 --beam-size 1 --vad
```

### 4. Deploy ออนไลน์ด้วย Docker / Hugging Face Spaces

โปรเจกต์มี `Dockerfile` และ Endpoint `GET /health` พร้อมสำหรับการ Deploy บน **Hugging Face Spaces (Docker SDK)** (พอร์ต `7860`):

```bash
docker build -t scamsense-th .
docker run -p 7860:7860 scamsense-th
```

---

## คุณสมบัติเด่นที่ปรับปรุงแล้ว
- **Fast Startup & Clean Lifecycle:** โหลดโมเดลผ่าน FastAPI `lifespan` ไม่เกิดปัญหาโหลดซ้ำเมื่อรัน multi-workers
- **High Performance Audio Clipping:** ตัดเสียงผ่าน FFmpeg `-t` ตั้งแต่ขั้นตอนแปลงไฟล์ ช่วยลดเวลาและหน่วยความจำ RAM อย่างมาก
- **Memory Safety & File Leak Prevention:** สตรีมไฟล์อัปโหลดเป็นชิ้นส่วน (Chunks) พร้อมจำกัดขนาดไม่เกิน 50MB และจัดการลบไฟล์ชั่วคราวอย่างรัดกุม
- **Extended Token Context:** ขยายขนาด Context Window ใน WangchanBERTa (`max_length=416`) เพื่อให้อ่านบทสนทนาได้ครบถ้วนโดยไม่ตัดตอนประโยคสำคัญ
