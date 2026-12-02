# ScamSense TH — Thai Call-Center Scam Detection (Early 5–15s)

[![Hugging Face Classifier](https://img.shields.io/badge/%F0%9F%A4%97%20Model-WangchanBERTa%20Scam-yellow)](https://huggingface.co/thanawatcauynukul/scamsense-wangchanberta)
[![Hugging Face ASR](https://img.shields.io/badge/%F0%9F%A4%97%20ASR-Whisper%20TH%20CT2%20INT8-blue)](https://huggingface.co/thanawatcauynukul/scamsense-whisper-ct2)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Deploy-Docker%20%2F%20HF%20Spaces-2496ED)](./Dockerfile)

**ScamSense TH** คือระบบ AI สำหรับคัดกรองและประเมินความเสี่ยงสายสนทนาแก๊งคอลเซ็นเตอร์ภาษาไทย **ตั้งแต่ 5–15 วินาทีแรกของการสนทนา (Early Detection)** ออกแบบให้ทำงานแบบ **100% Local / Open-Source (Privacy-First)** โดยไม่ต้องส่งเสียงสนทนาออกไปยัง API ภายนอก

![ScamSense TH Demo](docs/demo-preview.jpg)

---

## สถาปัตยกรรมระบบ (System Architecture)

ระบบทำงานแบบ 2-Stage Pipeline ผสานโมเดลแปลงเสียงภาษาไทย (ASR) เข้ากับโมเดลจำแนกบริบทภาษาไทย (Fine-tuned Transformer):

```mermaid
flowchart LR
    A["🎙️ Audio Input<br/>(.m4a / .wav / .mp3 / Mic)"] --> B["✂️ FFmpeg Preprocessing<br/>Clip 5–15s · 16kHz Mono"]
    B --> C["👂 Thonburian Whisper Medium<br/>(CTranslate2 INT8 + Silero VAD)"]
    C --> D["📝 Thai Transcript"]
    D --> E["🧠 Fine-tuned WangchanBERTa<br/>(Sequence Classification · 2 Classes)"]
    E --> F["🚨 Risk Score (0–100%)<br/>+ Scam Category Tag<br/>+ AOC 1441 Actionable Alert"]
```

---

## โมเดล AI และการเทรน (Model Training & Engineering)

ไฟล์น้ำหนักโมเดลขนาดใหญ่ (~1.15 GB) ถูกโฮสต์แยกไว้บน **Hugging Face Hub** ตามมาตรฐานงาน ML/AI โดยระบบจะดาวน์โหลดและแคชให้อัตโนมัติเมื่อรันครั้งแรก:

| องค์ประกอบ | โมเดลต้นทาง (Base Model) | Hugging Face Repository | รูปแบบและขนาด |
| :--- | :--- | :--- | :--- |
| **Scam Classifier (NLP)** | `airesearch/wangchanberta-base-att-spm-uncased` | [`thanawatcauynukul/scamsense-wangchanberta`](https://huggingface.co/thanawatcauynukul/scamsense-wangchanberta) | `CamembertForSequenceClassification` (`model.safetensors`, ~421 MB) |
| **Speech-to-Text (ASR)** | Thonburian Whisper Medium (`biodatlab/whisper-th-medium-combined`) | [`thanawatcauynukul/scamsense-whisper-ct2`](https://huggingface.co/thanawatcauynukul/scamsense-whisper-ct2) | CTranslate2 **INT8 Quantized** (`model.bin`, ~734 MB) |

### 1. การออกแบบชุดข้อมูลและการทดสอบ Domain Shift (TTS → Real Voice)
- **Training Data (Synthetic TTS & Thai Call Scripts):** สร้างบทสนทนาภาษาไทย 2 คลาส คือ `label 0` (สายสนทนาปกติ รวมถึงสายธนาคาร/บริการจริงที่มีคำเสี่ยงเพื่อลด False Positive) และ `label 1` (สายมิจฉาชีพ เช่น แอบอ้างตำรวจ/พัสดุผิดกฎหมาย, แอบอ้างธนาคารขอ OTP, หลอกถูกรางวัล, หลอกลงทุน/งานออนไลน์, แอบอ้างญาติยืมเงินด่วน)
- **Real-World Test Set (`real_test/`):** อัดเสียงคนจริงจำนวน **60 คลิป** (สายมิจฉาชีพ 30 คลิป + สายปกติ 30 คลิป) จากผู้พูด 3 คน ภายใต้ 3 สภาพแวดล้อมจริง (เสียงเงียบ, มีเสียงรบกวนรอบข้าง, และเสียงเปิดลำโพงโทรศัพท์จริง) ใช้สำหรับ **วัดผลเท่านั้น (ห้ามนำเข้าเทรน)** เพื่อพิสูจน์ความสามารถในการใช้งานจริง

### 2. การ Fine-tune WangchanBERTa (Hyperparameters)
ค่าพารามิเตอร์จริงที่ใช้ในการเทรนโมเดล (อ้างอิงจาก `training_args.bin`):

| Parameter | Value |
| :--- | :--- |
| Architecture | `CamembertForSequenceClassification` (12 Layers, 768 Hidden, 12 Attention Heads) |
| Tokenizer | SentencePiece (`vocab_size = 25,005`) |
| Learning Rate | `2e-5` (Linear Scheduler) |
| Optimizer | `AdamW` (`adamw_torch_fused`, `weight_decay = 0.01`) |
| Batch Size | `16` (Train & Eval) |
| Epochs | `3` (Evaluation per Epoch, Best Model by `loss`) |
| Precision / Seed | `float32` / `seed = 42` |
| Inference Max Length | `416` tokens |

### 3. การปรับจูน ASR สำหรับการรันบน CPU
- แปลง Thonburian Whisper Medium เป็น **CTranslate2 INT8** เพื่อลดการใช้ RAM และเพิ่มความเร็วบน CPU โดยไม่ต้องพึ่งพา GPU
- ใช้ **FFmpeg `-t`** ตัดความยาวเสียง (5 / 10 / 15 วินาที) ตั้งแต่ขั้นตอนแปลงไฟล์ ช่วยลดการใช้ RAM และเวลาโหลดเสียงขนาดยาว
- เปิดใช้ **Silero VAD Filter** (`vad_filter=True`) และ `condition_on_previous_text=False` เพื่อตัดช่วงเงียบและลดอาการถอดคำซ้ำ/หลอนคำ

---

## ผลการประเมินบนเสียงคนจริง (Real-World Benchmark)

ผลทดสอบ A/B Benchmark บนชุดตัวอย่างเสียงคนจริง (`real_test`, Balanced Sample 10 คลิป) ด้วยสคริปต์ [`evaluate.py`](./evaluate.py):

| การตั้งค่า Whisper | ช่วงเวลา (Time Window) | Accuracy | Precision | Recall | F1-Score | เวลาเฉลี่ย/คลิป (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `beam_size=1` | 5 วินาที | 90.00% | 100.00% | 80.00% | 88.89% | **9.11s** |
| `beam_size=1` | **15 วินาที** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **14.59s** |
| `beam_size=3 + VAD` | 5 วินาที | 90.00% | 100.00% | 80.00% | 88.89% | 11.46s |
| `beam_size=3 + VAD` | **15 วินาที** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | 19.18s |

**ข้อค้นพบจากการทดลอง (Key Findings):**
- ช่วงเวลา **5 วินาทีแรก** บางสายยังอยู่ในช่วงทักทายหรือเสียงเพี้ยนจากคำเฉพาะ ทำให้เกิด False Negative ได้เล็กน้อย (Recall 80%)
- ช่วงเวลา **15 วินาที** เป็นจุดที่เหมาะสมที่สุด (Sweet Spot) สามารถจับเจตนาหลอกลวงได้อย่างแม่นยำ 100% บนชุดทดสอบ
- การตั้ง `beam_size=1` ร่วมกับ `vad_filter=True` ให้สมดุลระหว่างความเร็วและความแม่นยำดีที่สุดสำหรับการรันบน CPU

> สามารถรันวัดผลครบทั้ง 60 คลิปในเครื่องได้ด้วยคำสั่ง:
> ```bash
> python evaluate.py --windows 5,10,15 --beam-size 1 --vad
> ```

---

## โครงสร้างโปรเจกต์

```text
scamsense-web/
├── app.py                  # FastAPI entry point, lifespan, /health และ API routes
├── config.py               # พาธ, การตั้งค่า Hugging Face, ค่าคงที่ และกฎหมวดหมู่มิจฉาชีพ
├── services/
│   ├── asr.py              # บริการแปลง/ตัดเสียงด้วย FFmpeg และถอดเสียงด้วย Whisper
│   └── classifier.py       # บริการจำแนกข้อความด้วย WangchanBERTa และระบุประเภทมุก
├── static/
│   ├── app.js              # Frontend JavaScript (Drag & Drop, Mic, History)
│   └── styles.css          # Custom CSS
├── templates/
│   └── index.html          # หน้าเว็บหลัก (TailwindCSS)
├── docs/
│   ├── demo-preview.jpg    # ภาพตัวอย่างหน้าเว็บ
│   └── HF_MODEL_CARD.md    # Model Card สำหรับหน้า Hugging Face Hub
├── evaluate.py             # สคริปต์วัดผล Benchmark บนชุดทดสอบเสียงจริง
├── real_test/              # ชุดไฟล์เสียงทดสอบจริง 60 คลิป (.m4a)
├── Dockerfile              # Docker Image (CPU-only PyTorch + FFmpeg) สำหรับ HF Spaces
├── requirements.txt        # Python Dependencies
└── README.md
```

---

## การติดตั้งและใช้งาน (Quick Start)

### 1. รันในเครื่อง (Local)
```bash
git clone https://github.com/thanawat-c/scamsense-web.git
cd scamsense-web

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

uvicorn app:app --reload --port 8000
```
เปิดเบราว์เซอร์ที่ [http://localhost:8000](http://localhost:8000) *(เมื่อรันครั้งแรก ระบบจะดาวน์โหลดโมเดลจาก Hugging Face Hub อัตโนมัติ)*

### 2. รันด้วย Docker / Deploy บน Hugging Face Spaces
```bash
docker build -t scamsense-th .
docker run -p 7860:7860 scamsense-th
```

---

## Privacy & Security Design
- **Zero-Data Retention:** ไฟล์เสียงที่อัปโหลดจะถูกประมวลผลแบบชั่วคราว (Streaming Chunk + จำกัด 50MB + Timeout 60s) และลบทิ้งทันทีหลังวิเคราะห์เสร็จ ไม่มีการเก็บเสียงหรือบทสนทนาลงฐานข้อมูลบนเซิร์ฟเวอร์
- **Local Browser History:** ประวัติการตรวจ 8 รายการล่าสุดเก็บอยู่ใน `localStorage` บนเบราว์เซอร์ของผู้ใช้เองเท่านั้น สามารถกดล้างได้ทันที
