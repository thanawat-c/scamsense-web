import os
import subprocess
import tempfile
from typing import Optional

import librosa
from fastapi import HTTPException
from faster_whisper import WhisperModel

from config import (
    FFMPEG_BIN,
    FFMPEG_TIMEOUT_SECONDS,
    HF_WHISPER_CT2_REPO,
    WHISPER_BEAM_SIZE,
    WHISPER_CT2_PATH,
)


class ASRService:
    """Handles audio conversion/clipping via FFmpeg and Thai speech-to-text via faster-whisper."""

    def __init__(self) -> None:
        self.model: Optional[WhisperModel] = None

    def load(self) -> None:
        source = WHISPER_CT2_PATH if os.path.isdir(WHISPER_CT2_PATH) else HF_WHISPER_CT2_REPO
        print(f"กำลังโหลด Thonburian Whisper Medium (faster-whisper int8) จาก: {source} ...")
        self.model = WhisperModel(source, device="cpu", compute_type="int8")

    def preprocess_audio(self, raw_path: str, clip_duration: Optional[int]):
        fd_wav, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd_wav)
        try:
            ffmpeg_cmd = [FFMPEG_BIN, "-y"]
            if clip_duration is not None:
                ffmpeg_cmd.extend(["-t", str(clip_duration)])
            ffmpeg_cmd.extend(["-i", raw_path, "-ar", "16000", "-ac", "1", wav_path])

            try:
                proc = subprocess.run(
                    ffmpeg_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=FFMPEG_TIMEOUT_SECONDS,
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

            y, _ = librosa.load(wav_path, sr=16000)
            if len(y) == 0:
                raise HTTPException(status_code=400, detail="ไฟล์เสียงไม่มีข้อมูล")

            return librosa.util.normalize(y).astype("float32")
        finally:
            if os.path.exists(wav_path):
                try:
                    os.remove(wav_path)
                except OSError:
                    pass

    def transcribe(self, audio_array) -> str:
        if self.model is None:
            raise RuntimeError("โมเดล ASR ยังไม่พร้อมใช้งาน กรุณารอสักครู่")

        segments, _ = self.model.transcribe(
            audio_array,
            language="th",
            beam_size=WHISPER_BEAM_SIZE,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        return "".join(seg.text for seg in segments).strip()
