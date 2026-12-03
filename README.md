# ScamSense TH — Thai Call-Center Scam Detection (Early 5–15s)

[![Live Demo](https://img.shields.io/badge/Live_Demo-Azure_Container_Apps-10B981?style=flat-square&logo=microsoftazure&logoColor=white)](https://scamsense-web.nicehill-b4a8b476.japaneast.azurecontainerapps.io)
[![Hugging Face Classifier](https://img.shields.io/badge/HuggingFace-WangchanBERTa-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/thanawatcauynukul/scamsense-wangchanberta)
[![Hugging Face ASR](https://img.shields.io/badge/HuggingFace-Whisper_TH_CT2_INT8-3B82F6?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/thanawatcauynukul/scamsense-whisper-ct2)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?style=flat-square&logo=docker&logoColor=white)](./Dockerfile)

**ScamSense TH** เป็นระบบปัญญาประดิษฐ์สำหรับคัดกรองและประเมินความเสี่ยงสายสนทนามิจฉาชีพภาษาไทยภายใน **5–15 วินาทีแรกของการสนทนา (Early Detection)** ออกแบบภายใต้แนวคิด **100% Self-Hosted & Privacy-First** โดยประมวลผลทั้งหมดด้วยโมเดล Open-Source ภายในระบบ ไม่มีการส่งข้อมูลเสียงออกไปยัง API ภายนอก

**Live Production Demo:** [https://scamsense-web.nicehill-b4a8b476.japaneast.azurecontainerapps.io](https://scamsense-web.nicehill-b4a8b476.japaneast.azurecontainerapps.io) *(Azure Container Apps · Serverless Scale-to-Zero)*

<p align="center">
  <img src="./docs/demo-preview.jpg" alt="ScamSense TH Web Interface" width="100%" />
</p>

---

## 1. สถาปัตยกรรมระบบ (System Architecture)

ระบบทำงานในรูปแบบ 2-Stage Pipeline โดยผสานโมเดลแปลงเสียงพูดภาษาไทย (Automatic Speech Recognition) เข้ากับโมเดลภาษาที่ผ่านการ Fine-tune สำหรับจำแนกบริบทบทสนทนา:

```mermaid
flowchart LR
    A["Audio Input<br/>(.m4a / .wav / .mp3 / Mic)"] --> B["FFmpeg Preprocessing<br/>Clip 5–15s · 16kHz Mono"]
    B --> C["Thonburian Whisper Medium<br/>(CTranslate2 INT8 + Silero VAD)"]
    C --> D["Thai Transcript"]
    D --> E["Fine-tuned WangchanBERTa<br/>(Sequence Classification · 2 Classes)"]
    E --> F["Risk Score (0–100%)<br/>+ Scam Pattern Category<br/>+ Actionable Alert (AOC 1441)"]
```

---

## 2. โมเดลและการฝึกสอน (Models & Training Methodology)

ไฟล์พารามิเตอร์ของโมเดล (~1.15 GB) ถูกจัดเก็บบน **Hugging Face Hub** ตามมาตรฐานงาน Machine Learning โดยระบบจะดาวน์โหลดและจัดเก็บแคชโดยอัตโนมัติในการเริ่มต้นใช้งานครั้งแรก:

| ส่วนประกอบ | โมเดลต้นทาง (Base Model) | Hugging Face Repository | สถาปัตยกรรมและขนาด |
| :--- | :--- | :--- | :--- |
| **Scam Classifier (NLP)** | `airesearch/wangchanberta-base-att-spm-uncased` | [`thanawatcauynukul/scamsense-wangchanberta`](https://huggingface.co/thanawatcauynukul/scamsense-wangchanberta) | `CamembertForSequenceClassification` (`model.safetensors`, ~421 MB) |
| **Speech-to-Text (ASR)** | Thonburian Whisper Medium (`biodatlab/whisper-th-medium-combined`) | [`thanawatcauynukul/scamsense-whisper-ct2`](https://huggingface.co/thanawatcauynukul/scamsense-whisper-ct2) | CTranslate2 **INT8 Quantized** (`model.bin`, ~734 MB) |

### 2.1 การออกแบบชุดข้อมูลและการประเมิน Domain Shift (TTS → Real Voice)
- **Training Dataset:** บทสนทนาภาษาไทย 2 คลาส ได้แก่ `label 0` (สายสนทนาปกติ รวมถึงบทสนทนาจากธนาคารหรือหน่วยงานจริงที่มีคำศัพท์ใกล้เคียง เพื่อลดอัตรา False Positive) และ `label 1` (สายมิจฉาชีพครอบคลุมหลายรูปแบบ เช่น แอบอ้างเจ้าหน้าที่/คดีความ, แอบอ้างธนาคารขอรหัส OTP, แจ้งถูกรางวัล/เรียกเก็บค่าธรรมเนียม, ชักชวนลงทุน/งานออนไลน์ และแอบอ้างบุคคลใกล้ชิดขอยืมเงิน)
- **Real-World Hold-out Test Set (`real_test/`):** ชุดเสียงบันทึกจากผู้พูดจริงจำนวน **60 คลิป** (สายมิจฉาชีพ 30 คลิป และสายปกติ 30 คลิป) จากผู้พูด 3 คน ภายใต้ 3 สภาพแวดล้อมจริง (สภาพแวดล้อมเงียบ, มีเสียงรบกวน และบันทึกผ่านลำโพงโทรศัพท์) โดยแยกออกจากการฝึกสอนอย่างเด็ดขาด (Strict Hold-out Set) เพื่อวัดความสามารถในการใช้งานจริง

### 2.2 พารามิเตอร์การ Fine-tune WangchanBERTa (Hyperparameters)
อ้างอิงจากค่าจริงที่บันทึกใน `training_args.bin`:

| Parameter | Value |
| :--- | :--- |
| Architecture | `CamembertForSequenceClassification` (12 Layers, 768 Hidden, 12 Attention Heads) |
| Tokenizer | SentencePiece (`vocab_size = 25,005`) |
| Learning Rate | `2e-5` (Linear Scheduler) |
| Optimizer | `AdamW` (`adamw_torch_fused`, `weight_decay = 0.01`) |
| Batch Size | `16` (Train & Eval) |
| Epochs | `3` (Evaluation per Epoch, Best Checkpoint by `loss`) |
| Precision / Seed | `float32` / `seed = 42` |
| Inference Max Length | `416` tokens |

### 2.3 การเพิ่มประสิทธิภาพ ASR สำหรับการประมวลผลบน CPU
- แปลงโมเดล Thonburian Whisper Medium เป็นรูปแบบ **CTranslate2 INT8** เพื่อลดการใช้หน่วยความจำและเพิ่มความเร็วในการประมวลผลบน CPU
- ใช้ **FFmpeg `-t`** เพื่อตัดช่วงเวลาของไฟล์เสียง (5 / 10 / 15 วินาที) ตั้งแต่ขั้นตอนการแปลงไฟล์ ช่วยลดการใช้หน่วยความจำและเวลาในการโหลดไฟล์ขนาดใหญ่
- เปิดใช้งาน **Silero VAD Filter** (`vad_filter=True`) ร่วมกับ `condition_on_previous_text=False` เพื่อตัดช่วงความเงียบและลดความคลาดเคลื่อนจากการถอดเสียงซ้ำ (Hallucination)

---

## 3. ผลการทดลองและเปรียบเทียบโมเดล (Experimental Results)

### 3.1 การเปรียบเทียบ 7 โมเดลบนชุดทดสอบหลัก (`n = 2,129` คลิป · ช่วงเวลา 15 วินาที)
ผลการประเมินจาก [`notebooks/99_compare_results.ipynb`](./notebooks/99_compare_results.ipynb) แสดงให้เห็นว่า **WangchanBERTa** มีประสิทธิภาพสูงสุดเป็นอันดับ 1 ในทุกตัวชี้วัดหลัก:

| อันดับ | โมเดล (Method) | Accuracy | Precision (Scam) | Recall (Scam) | F1-Score (Scam) | ROC-AUC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **WangchanBERTa (Deployed)** | **99.34%** | 99.31% | **99.31%** | **0.9931** | **0.9998** |
| 2 | wav2vec2 (Fine-tuned) | 98.83% | 98.53% | 99.01% | 0.9877 | 0.9991 |
| 3 | TF-IDF + Logistic Regression | 98.78% | **99.50%** | 97.93% | 0.9871 | 0.9989 |
| 4 | wav2vec2 (Frozen) | 97.23% | 97.32% | 96.84% | 0.9708 | 0.9954 |
| 5 | CNN (Spectrogram) | 91.97% | 90.33% | 93.09% | 0.9169 | 0.9747 |
| 6 | MFCC + SVM | 77.31% | 72.01% | 85.59% | 0.7821 | 0.8702 |
| 7 | LLM (Zero-shot) | 67.64% | 85.53% | 38.50% | 0.5310 | 0.6629 |

### 3.2 การทดสอบ Domain Shift บนชุดเสียงคนจริง (`real_test`, `n = 60` คลิป)
เปรียบเทียบค่า **F1-Score (Scam)** แยกตามช่วงเวลา 5, 10 และ 15 วินาที จาก [`notebooks/40_real_test.ipynb`](./notebooks/40_real_test.ipynb):

| โมเดล (Method) | F1 @ 5 วินาที | F1 @ 10 วินาที | F1 @ 15 วินาที |
| :--- | :---: | :---: | :---: |
| **WangchanBERTa (Deployed)** | **0.889** *(Acc 90.0%, P 100%, R 80%)* | **0.947** *(Acc 95.0%, P 100%, R 90%)* | **0.929** |
| TF-IDF + Logistic Regression | 0.500 | 0.846 | 0.909 |
| LLM (Zero-shot) | 0.235 | 0.605 | 0.931 |
| wav2vec2 (Fine-tuned) | 0.723 | 0.868 | 0.800 |
| CNN (Spectrogram) | — | — | 0.698 |
| MFCC + SVM | — | — | 0.651 |
| wav2vec2 (Frozen) | 0.605 | 0.578 | 0.636 |

**สรุปผลการวิเคราะห์ (Key Findings):**
- **ประสิทธิภาพการตรวจจับช่วงต้นสาย (Early Detection):** โมเดล **WangchanBERTa** ให้ประสิทธิภาพสูงสุดเหนือทุกโมเดลในช่วง 5 วินาที (`F1 = 0.889`) และ 10 วินาที (`F1 = 0.947`) โดยมีค่า Precision `100%` (ไม่เกิด False Positive บนชุดทดสอบสายสนทนาปกติ)
- **ความทนทานต่อ Domain Shift (TTS → Real Voice):** โมเดลกลุ่ม Audio-only (`wav2vec2`, `CNN`, `MFCC+SVM`) มีประสิทธิภาพลดลงอย่างมีนัยสำคัญเมื่อทดสอบกับเสียงพูดจริงและเสียงรบกวน ขณะที่สถาปัตยกรรม 2-Stage (**Whisper + WangchanBERTa**) สามารถรักษาความแม่นยำได้สูงถึง `95.0%`
- **ความสมดุลด้านการประมวลผลบน CPU:** การกำหนดค่า `beam_size=1` ร่วมกับ `vad_filter=True` ให้ความสมดุลที่ดีที่สุดระหว่างเวลาตอบสนอง (Latency) และความแม่นยำในการใช้งานจริงโดยไม่จำเป็นต้องใช้ GPU

---

## 4. Training & Experiment Notebooks

| ไฟล์ Notebook | คำอธิบาย |
| :--- | :--- |
| [`00_setup_data.ipynb`](./notebooks/00_setup_data.ipynb) | การเตรียมชุดข้อมูลและการแบ่ง Train/Validation/Test Split |
| [`01_transcribe_whisper.ipynb`](./notebooks/01_transcribe_whisper.ipynb) | การถอดเสียงบทสนทนาภาษาไทยด้วย Thonburian Whisper |
| [`30_tfidf_lr.ipynb`](./notebooks/30_tfidf_lr.ipynb) | การฝึกสอนและประเมินผลโมเดลพื้นฐาน TF-IDF + Logistic Regression |
| [`31_wangchanberta.ipynb`](./notebooks/31_wangchanberta.ipynb) | **การ Fine-tune โมเดลหลัก WangchanBERTa (3 Epochs, lr=2e-5)** |
| [`32_llm.ipynb`](./notebooks/32_llm.ipynb) | การทดลองเปรียบเทียบประสิทธิภาพด้วย LLM Zero-shot |
| [`40_real_test.ipynb`](./notebooks/40_real_test.ipynb) | การประเมินผลทุกโมเดลบนชุดเสียงผู้พูดจริง 60 คลิป (5s / 10s / 15s) |
| [`99_compare_results.ipynb`](./notebooks/99_compare_results.ipynb) | การสรุปตารางเปรียบเทียบ กราฟประสิทธิภาพ และ Error Analysis |

การประเมินผลด้วยสคริปต์ Benchmark บนเครื่อง:
```bash
python evaluate.py --windows 5,10,15 --beam-size 1 --vad
```

---

## 5. โครงสร้างโปรเจกต์ (Project Structure)

```text
scamsense-web/
├── app.py                  # FastAPI entry point, async model startup, /health และ API routes
├── config.py               # การตั้งค่าพาธ, โมเดล Hugging Face และกฎจำแนกรูปแบบการหลอกลวง
├── services/
│   ├── asr.py              # บริการแปลง/ตัดเสียงด้วย FFmpeg และถอดเสียงด้วย faster-whisper
│   └── classifier.py       # บริการจำแนกข้อความด้วย WangchanBERTa และระบุหมวดหมู่ความเสี่ยง
├── static/
│   ├── app.js              # Frontend JavaScript (Drag & Drop, Recording, History)
│   └── styles.css          # Custom Stylesheet
├── templates/
│   └── index.html          # หน้าเว็บหลัก (TailwindCSS)
├── docs/
│   ├── demo-preview.jpg    # ภาพตัวอย่างหน้าเว็บแอปพลิเคชัน
│   └── HF_MODEL_CARD.md    # เอกสาร Model Card สำหรับ Hugging Face Hub
├── notebooks/              # Jupyter/Colab Notebooks สำหรับการฝึกสอนและประเมินผล
├── evaluate.py             # สคริปต์ Benchmark สำหรับชุดทดสอบเสียงจริง
├── real_test/              # ชุดไฟล์เสียงผู้พูดจริง 60 คลิป (.m4a)
├── .github/workflows/
│   └── docker-publish.yml  # CI/CD Build & Publish Docker Image ไปยัง GHCR อัตโนมัติ
├── Dockerfile              # Docker Image (CPU-only PyTorch + FFmpeg + Pre-baked Models)
├── requirements.txt        # Python Dependencies
└── README.md
```

---

## 6. การติดตั้งและใช้งาน (Installation & Deployment)

### 6.1 การติดตั้งบนเครื่อง (Local Development)
```bash
git clone https://github.com/thanawat-c/scamsense-web.git
cd scamsense-web

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

uvicorn app:app --reload --port 8000
```
เข้าใช้งานที่ [http://localhost:8000](http://localhost:8000) *(ในการเริ่มต้นครั้งแรก ระบบจะดาวน์โหลดโมเดลจาก Hugging Face Hub โดยอัตโนมัติ)*

### 6.2 การใช้งานผ่าน Docker และ Production Deployment
```bash
docker build -t scamsense-th .
docker run -p 7860:7860 scamsense-th
```
สำหรับ Production ระบบเชื่อมต่อ CI/CD ผ่าน GitHub Actions (`.github/workflows/docker-publish.yml`) เพื่อสร้างและเผยแพร่ Image ไปยัง GitHub Container Registry (`ghcr.io`) สำหรับให้บริการบน **Azure Container Apps**

---

## 7. ความเป็นส่วนตัวและความปลอดภัย (Privacy & Security Design)
- **Zero-Data Retention:** ไฟล์เสียงที่อัปโหลดจะถูกประมวลผลผ่านไฟล์ชั่วคราวแบบสตรีม (จำกัดขนาด 50 MB และ Timeout 60 วินาที) และถูกลบออกจากเซิร์ฟเวอร์ทันทีเมื่อประมวลผลเสร็จสิ้น ไม่มีการจัดเก็บเสียงหรือบทสนทนาในฐานข้อมูลฝั่งเซิร์ฟเวอร์
- **Client-Side History:** ประวัติการตรวจสอบ 8 รายการล่าสุดจัดเก็บไว้ใน `localStorage` ของเบราว์เซอร์ผู้ใช้งานเท่านั้น และสามารถลบออกได้ทันที
