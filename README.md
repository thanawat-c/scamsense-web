# ScamSense TH — Thai Call-Center Scam Detection (Early 5–15s)

[![Live Demo](https://img.shields.io/badge/Live_Demo-Azure_Container_Apps-10B981?style=flat-square&logo=microsoftazure&logoColor=white)](https://scamsense-web.nicehill-b4a8b476.japaneast.azurecontainerapps.io)
[![Hugging Face Classifier](https://img.shields.io/badge/HuggingFace-WangchanBERTa-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/thanawatcauynukul/scamsense-wangchanberta)
[![Hugging Face ASR](https://img.shields.io/badge/HuggingFace-Whisper_TH_CT2_INT8-3B82F6?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/thanawatcauynukul/scamsense-whisper-ct2)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?style=flat-square&logo=docker&logoColor=white)](./Dockerfile)

**ScamSense TH** คือระบบ AI สำหรับคัดกรองและประเมินความเสี่ยงสายสนทนาแก๊งคอลเซ็นเตอร์ภาษาไทย **ตั้งแต่ 5–15 วินาทีแรกของการสนทนา (Early Detection)** ออกแบบให้ทำงานแบบ **100% Local / Open-Source (Privacy-First)** โดยไม่ต้องส่งเสียงสนทนาออกไปยัง API ภายนอก

🌐 **Live Demo:** [https://scamsense-web.nicehill-b4a8b476.japaneast.azurecontainerapps.io](https://scamsense-web.nicehill-b4a8b476.japaneast.azurecontainerapps.io) *(Hosted on Azure Container Apps · Serverless Scale-to-Zero)*

<p align="center">
  <img src="./docs/demo-preview.jpg" alt="ScamSense TH Demo" width="100%" />
</p>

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

## ผลการทดลองและเปรียบเทียบโมเดล (Experimental Results)

### 1. เปรียบเทียบ 7 โมเดลบนชุดทดสอบหลัก (`n = 2,129` คลิป · ช่วงเวลา 15 วินาที)
จากการทดลองเปรียบเทียบใน [`notebooks/99_compare_results.ipynb`](./notebooks/99_compare_results.ipynb) โมเดล **WangchanBERTa** ทำคะแนนสูงสุดเป็นอันดับ 1 ในทุกตัวชี้วัด:

| อันดับ | โมเดล (Method) | Accuracy | Precision (Scam) | Recall (Scam) | F1-Score (Scam) | ROC-AUC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **WangchanBERTa (Deployed)** | **99.34%** | 99.31% | **99.31%** | **0.9931** | **0.9998** |
| 🥈 | wav2vec2 (Fine-tuned) | 98.83% | 98.53% | 99.01% | 0.9877 | 0.9991 |
| 🥉 | TF-IDF + Logistic Regression | 98.78% | **99.50%** | 97.93% | 0.9871 | 0.9989 |
| 4 | wav2vec2 (Frozen) | 97.23% | 97.32% | 96.84% | 0.9708 | 0.9954 |
| 5 | CNN (Spectrogram) | 91.97% | 90.33% | 93.09% | 0.9169 | 0.9747 |
| 6 | MFCC + SVM | 77.31% | 72.01% | 85.59% | 0.7821 | 0.8702 |
| 7 | LLM (Zero-shot) | 67.64% | 85.53% | 38.50% | 0.5310 | 0.6629 |

### 2. การทดสอบ Domain Shift บนเสียงคนจริง (`real_test`, `n = 60` คลิป)
วัดค่า **F1-Score (Scam)** แยกตามความยาวเสียง 5 วิ / 10 วิ / 15 วิ จาก [`notebooks/40_real_test.ipynb`](./notebooks/40_real_test.ipynb):

| โมเดล (Method) | F1 @ 5 วินาที | F1 @ 10 วินาที | F1 @ 15 วินาที |
| :--- | :---: | :---: | :---: |
| **WangchanBERTa (Deployed)** | **0.889** *(Acc 90.0%, P 100%, R 80%)* | **0.947** *(Acc 95.0%, P 100%, R 90%)* | **0.929** |
| TF-IDF + Logistic Regression | 0.500 | 0.846 | 0.909 |
| LLM (Zero-shot) | 0.235 | 0.605 | 0.931 |
| wav2vec2 (Fine-tuned) | 0.723 | 0.868 | 0.800 |
| CNN (Spectrogram) | — | — | 0.698 |
| MFCC + SVM | — | — | 0.651 |
| wav2vec2 (Frozen) | 0.605 | 0.578 | 0.636 |

**ข้อค้นพบสำคัญ (Key Findings):**
- **Early Detection ดีที่สุด:** **WangchanBERTa** ชนะทุกโมเดลขาดลอยในช่วงต้นสาย (**5 วิ F1 = 0.889** และ **10 วิ F1 = 0.947**) ด้วย Precision **100%** (ไม่เตือนผิดบนสายปกติแม้แต่สายเดียว)
- **ทนทานต่อ Domain Shift (TTS → เสียงคนจริง):** โมเดลกลุ่ม Audio-only (`wav2vec2`, `CNN`, `MFCC+SVM`) คะแนนตกลงอย่างชัดเจนเมื่อเจอเสียงคนจริง/เสียงรบกวน ขณะที่ Pipeline **Whisper + WangchanBERTa** รักษาความแม่นยำได้สูงสุดถึง 95%
- **Inference บน CPU:** การตั้ง `beam_size=1` ร่วมกับ `vad_filter=True` ให้สมดุลระหว่างความเร็วและความแม่นยำดีที่สุดสำหรับการรันบนเครื่องทั่วไปโดยไม่ต้องใช้ GPU

---

## Training & Experiment Notebooks (`notebooks/`)

| ไฟล์ Notebook | รายละเอียด |
| :--- | :--- |
| [`00_setup_data.ipynb`](./notebooks/00_setup_data.ipynb) | เตรียมข้อมูลและแบ่ง Train/Val/Test Split |
| [`01_transcribe_whisper.ipynb`](./notebooks/01_transcribe_whisper.ipynb) | ถอดเสียงบทสนทนาด้วย Thonburian Whisper |
| [`30_tfidf_lr.ipynb`](./notebooks/30_tfidf_lr.ipynb) | เทรนและวัดผล Baseline TF-IDF + Logistic Regression |
| [`31_wangchanberta.ipynb`](./notebooks/31_wangchanberta.ipynb) | **Fine-tune โมเดลหลัก WangchanBERTa (3 Epochs, lr=2e-5)** |
| [`32_llm.ipynb`](./notebooks/32_llm.ipynb) | ทดลองเปรียบเทียบกับ LLM Zero-shot |
| [`40_real_test.ipynb`](./notebooks/40_real_test.ipynb) | วัดผลทุกโมเดลบนชุดเสียงคนจริง 60 คลิป (5s / 10s / 15s) |
| [`99_compare_results.ipynb`](./notebooks/99_compare_results.ipynb) | รวมตาราง กราฟเปรียบเทียบ และ Error Analysis ทุกวิธี |

> สามารถรันวัดผลบนเครื่องได้เองด้วยคำสั่ง:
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
├── notebooks/              # Jupyter/Colab Notebooks การเทรนและเปรียบเทียบผลทั้งหมด
├── evaluate.py             # สคริปต์วัดผล Benchmark บนชุดทดสอบเสียงจริง
├── real_test/              # ชุดไฟล์เสียงทดสอบจริง 60 คลิป (.m4a)
├── .github/workflows/
│   └── docker-publish.yml  # CI/CD Build & Push Docker Image ไปยัง GHCR อัตโนมัติ
├── Dockerfile              # Docker Image (CPU-only PyTorch + FFmpeg + Pre-baked Models)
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

### 2. รันด้วย Docker / Deploy บน Azure Container Apps
```bash
docker build -t scamsense-th .
docker run -p 7860:7860 scamsense-th
```

---

## Privacy & Security Design
- **Zero-Data Retention:** ไฟล์เสียงที่อัปโหลดจะถูกประมวลผลแบบชั่วคราว (Streaming Chunk + จำกัด 50MB + Timeout 60s) และลบทิ้งทันทีหลังวิเคราะห์เสร็จ ไม่มีการเก็บเสียงหรือบทสนทนาลงฐานข้อมูลบนเซิร์ฟเวอร์
- **Local Browser History:** ประวัติการตรวจ 8 รายการล่าสุดเก็บอยู่ใน `localStorage` บนเบราว์เซอร์ของผู้ใช้เองเท่านั้น สามารถกดล้างได้ทันที
