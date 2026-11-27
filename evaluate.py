import argparse
import glob
import os
import shutil
import subprocess
import tempfile
import time

import librosa
import torch
import torch.nn.functional as F
from faster_whisper import WhisperModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "WangchanBERTa")
WHISPER_CT2_PATH = os.path.join(BASE_DIR, "models", "whisper-th-medium-ct2")
REAL_TEST_DIR = os.path.join(BASE_DIR, "real_test")

HF_WANGCHANBERTA_REPO = "thanawatcauynukul/scamsense-wangchanberta"
HF_WHISPER_CT2_REPO = "thanawatcauynukul/scamsense-whisper-ct2"

FFMPEG_BIN = shutil.which("ffmpeg")
if not FFMPEG_BIN:
    try:
        import imageio_ffmpeg
        FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        FFMPEG_BIN = "ffmpeg"


def load_audio_segment(audio_path: str, duration_sec: int | None):
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        cmd = [FFMPEG_BIN, "-y"]
        if duration_sec is not None:
            cmd.extend(["-t", str(duration_sec)])
        cmd.extend(["-i", audio_path, "-ar", "16000", "-ac", "1", wav_path])
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg failed on {audio_path}")
        y, _ = librosa.load(wav_path, sr=16000)
        if len(y) == 0:
            return None
        return librosa.util.normalize(y).astype("float32")
    finally:
        if os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description="Benchmark ScamSense TH on real_test audio clips.")
    parser.add_argument("--windows", type=str, default="5,10,15", help="Comma-separated seconds (e.g. 5,10,15)")
    parser.add_argument("--beam-size", type=int, default=1, help="Whisper beam size (default: 1)")
    parser.add_argument("--vad", action="store_true", default=True, help="Enable Silero VAD filter")
    parser.add_argument("--no-vad", dest="vad", action="store_false", help="Disable Silero VAD filter")
    parser.add_argument("--threshold", type=float, default=50.0, help="Scam probability threshold %% (default: 50.0)")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of files for quick testing (0 = all)")
    args = parser.parse_args()

    windows = [int(w.strip()) for w in args.windows.split(",") if w.strip()]
    audio_files = sorted([
        f for f in glob.glob(os.path.join(REAL_TEST_DIR, "*"))
        if os.path.splitext(f)[1].lower() in {".m4a", ".wav", ".mp3"}
        and ("label0" in os.path.basename(f) or "label1" in os.path.basename(f))
    ])

    if args.limit > 0:
        # Take balanced subset if limiting
        scam_files = [f for f in audio_files if "label1" in os.path.basename(f)]
        norm_files = [f for f in audio_files if "label0" in os.path.basename(f)]
        half = max(1, args.limit // 2)
        audio_files = scam_files[:half] + norm_files[: args.limit - half]

    if not audio_files:
        print(f"ไม่พบไฟล์ทดสอบใน {REAL_TEST_DIR}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    whisper_source = WHISPER_CT2_PATH if os.path.isdir(WHISPER_CT2_PATH) else HF_WHISPER_CT2_REPO
    scam_source = MODEL_PATH if os.path.isdir(MODEL_PATH) else HF_WANGCHANBERTA_REPO

    print(f"กำลังโหลด Whisper ({whisper_source}) | beam_size={args.beam_size}, vad_filter={args.vad}")
    asr_model = WhisperModel(whisper_source, device="cpu", compute_type="int8")

    print(f"กำลังโหลด WangchanBERTa ({scam_source}) บน {device}")
    tokenizer = AutoTokenizer.from_pretrained("airesearch/wangchanberta-base-att-spm-uncased")
    scam_model = AutoModelForSequenceClassification.from_pretrained(scam_source).to(device)
    scam_model.eval()

    print(f"\nเริ่มประเมินผลบนชุดทดสอบจำนวน {len(audio_files)} ไฟล์ (threshold={args.threshold}%)\n")

    for sec in windows:
        tp = tn = fp = fn = 0
        total_time = 0.0
        errors = []

        for path in audio_files:
            fname = os.path.basename(path)
            true_label = 1 if "label1" in fname else 0

            t0 = time.time()
            y = load_audio_segment(path, sec)
            if y is None:
                continue

            segments, _ = asr_model.transcribe(
                y,
                language="th",
                beam_size=args.beam_size,
                vad_filter=args.vad,
                condition_on_previous_text=False,
            )
            transcript = "".join(seg.text for seg in segments).strip()

            if not transcript:
                scam_prob = 0.0
            else:
                inputs = tokenizer(transcript, return_tensors="pt", truncation=True, max_length=416).to(device)
                with torch.no_grad():
                    logits = scam_model(**inputs).logits
                    probs = F.softmax(logits, dim=-1).squeeze().cpu().tolist()
                scam_prob = float(probs[1]) * 100.0

            elapsed = time.time() - t0
            total_time += elapsed

            pred_label = 1 if scam_prob >= args.threshold else 0
            if true_label == 1 and pred_label == 1:
                tp += 1
            elif true_label == 0 and pred_label == 0:
                tn += 1
            elif true_label == 0 and pred_label == 1:
                fp += 1
                errors.append(("FP", fname, scam_prob, transcript))
            else:
                fn += 1
                errors.append(("FN", fname, scam_prob, transcript))

        total = tp + tn + fp + fn
        acc = (tp + tn) / total * 100 if total else 0.0
        prec = tp / (tp + fp) * 100 if (tp + fp) else 0.0
        rec = tp / (tp + fn) * 100 if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        avg_lat = total_time / total if total else 0.0

        print("=" * 65)
        print(f"⏱️  Time Window: {sec} วินาที ({total} ไฟล์) | Avg Latency: {avg_lat:.2f}s/คลิป")
        print(f"   Accuracy : {acc:.2f}%  |  Precision: {prec:.2f}%")
        print(f"   Recall   : {rec:.2f}%  |  F1-Score : {f1:.2f}%")
        print(f"   Confusion: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
        if errors:
            print(f"   ❌ เคสที่ทายผิด ({len(errors)} เคส):")
            for kind, fname, prob, text in errors[:5]:
                print(f"      - [{kind}] {fname} (scam={prob:.1f}%): {text[:80]}")
            if len(errors) > 5:
                print(f"      ... และอีก {len(errors) - 5} เคส")
        print("=" * 65)


if __name__ == "__main__":
    main()
