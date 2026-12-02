import os
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import (
    CLASSIFIER_MAX_LENGTH,
    HF_WANGCHANBERTA_REPO,
    MODEL_PATH,
    SCAM_CATEGORY_RULES,
    TOKENIZER_REPO,
)


class ScamClassifierService:
    """Handles Thai scam text classification with WangchanBERTa and scam pattern categorization."""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[AutoModelForSequenceClassification] = None

    def load(self) -> None:
        source = MODEL_PATH if os.path.isdir(MODEL_PATH) else HF_WANGCHANBERTA_REPO
        print(f"กำลังโหลด WangchanBERTa จาก: {source} บนอุปกรณ์: {self.device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO)
        self.model = AutoModelForSequenceClassification.from_pretrained(source).to(self.device)
        self.model.eval()

    def classify(self, transcript: str) -> Tuple[float, float]:
        if self.tokenizer is None or self.model is None:
            raise RuntimeError("โมเดลยังไม่ถูกโหลด กรุณารอระบบเริ่มต้นสักครู่")

        inputs = self.tokenizer(
            transcript,
            return_tensors="pt",
            truncation=True,
            max_length=CLASSIFIER_MAX_LENGTH,
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = F.softmax(logits, dim=-1).squeeze().cpu().tolist()

        normal_prob = round(float(probs[0]) * 100.0, 2)
        scam_prob = round(float(probs[1]) * 100.0, 2)
        return normal_prob, scam_prob

    @staticmethod
    def detect_category(transcript: str, scam_prob: float) -> Optional[str]:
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
