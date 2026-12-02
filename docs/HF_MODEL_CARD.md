---
language:
- th
license: mit
base_model: airesearch/wangchanberta-base-att-spm-uncased
tags:
- text-classification
- scam-detection
- thai
- wangchanberta
- camembert
- call-center-scam
pipeline_tag: text-classification
---

# ScamSense TH — WangchanBERTa Thai Call-Center Scam Classifier

Fine-tuned **WangchanBERTa** (`airesearch/wangchanberta-base-att-spm-uncased`) model for early detection of Thai phone/call-center scams from transcribed speech (first 5–15 seconds of a call).

- **GitHub Repository:** [thanawat-c/scamsense-web](https://github.com/thanawat-c/scamsense-web)
- **Paired ASR Model (CTranslate2 INT8):** [thanawatcauynukul/scamsense-whisper-ct2](https://huggingface.co/thanawatcauynukul/scamsense-whisper-ct2)

## Label Mapping
| Label ID | Meaning |
| :---: | :--- |
| `0` | Normal conversation (สายสนทนาปกติ) |
| `1` | Scam / Fraudulent call (สายมิจฉาชีพ) |

## Training Details
- **Base Model:** `airesearch/wangchanberta-base-att-spm-uncased`
- **Architecture:** `CamembertForSequenceClassification`
- **Learning Rate:** `2e-5` (Linear Scheduler)
- **Optimizer:** `AdamW` (`weight_decay = 0.01`)
- **Batch Size:** `16`
- **Epochs:** `3` (Best checkpoint selected by validation `loss`)
- **Seed:** `42`
- **Training Strategy:** Trained on Thai scam/normal call scripts and evaluated on a dedicated 60-clip real human audio test set (`real_test`) across quiet, noisy, and phone-speaker conditions.

## Evaluation Results
- **Main Test Set (`n = 2,129`, 15s):** Accuracy **99.34%** | Precision **99.31%** | Recall **99.31%** | F1 **0.9931** | ROC-AUC **0.9998** (#1 out of 7 models)
- **Real Human Voice Test Set (`real_test`, `n = 60`):**
  - 5s: F1 **0.889** (Acc 90.0%, Precision 100%, Recall 80.0%)
  - 10s: F1 **0.947** (Acc 95.0%, Precision 100%, Recall 90.0%)
  - 15s: F1 **0.929**

## Usage

```python
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained("airesearch/wangchanberta-base-att-spm-uncased")
model = AutoModelForSequenceClassification.from_pretrained("thanawatcauynukul/scamsense-wangchanberta")
model.eval()

text = "สวัสดีครับ โทรจากฝ่ายความปลอดภัยธนาคาร บัญชีของคุณมีธุรกรรมผิดปกติ กรุณาบอกรหัส OTP ทันที"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=416)

with torch.no_grad():
    probs = F.softmax(model(**inputs).logits, dim=-1).squeeze().tolist()

print(f"Normal: {probs[0]*100:.2f}% | Scam: {probs[1]*100:.2f}%")
```
