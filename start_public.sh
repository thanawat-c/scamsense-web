#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PORT="${PORT:-8000}"
UVICORN_BIN="./venv/bin/uvicorn"

if [ ! -x "$UVICORN_BIN" ]; then
  echo "❌ ไม่พบ $UVICORN_BIN กรุณาติดตั้ง venv และ dependencies ก่อน"
  exit 1
fi

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "❌ ไม่พบคำสั่ง cloudflared กรุณาติดตั้งด้วย: brew install cloudflared"
  exit 1
fi

cleanup() {
  echo ""
  echo "🛑 กำลังปิดเซิร์ฟเวอร์ ScamSense TH ..."
  if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  echo "✅ ปิดระบบเรียบร้อยแล้ว"
}
trap cleanup EXIT INT TERM

echo "🚀 กำลังเปิดเซิร์ฟเวอร์ ScamSense TH (FE + BE) ที่ http://127.0.0.1:${PORT} ..."
"$UVICORN_BIN" app:app --host 127.0.0.1 --port "$PORT" &
SERVER_PID=$!

echo "⏳ รอระบบโหลดโมเดล AI (Whisper + WangchanBERTa) สักครู่..."
for _ in $(seq 1 120); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "❌ เซิร์ฟเวอร์หยุดทำงานก่อนพร้อมใช้งาน"
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" | grep -q '"models_loaded":true'; then
    break
  fi
  sleep 1
done

echo "✅ ระบบพร้อมใช้งานแล้ว!"
echo "🌐 กำลังเปิด Cloudflare Tunnel (คัดลอกลิงก์ https://*.trycloudflare.com ด้านล่างไปเปิดได้เลย)"
echo "   กด Ctrl+C เมื่อต้องการปิดเว็บสาธารณะ"
echo "--------------------------------------------------------------------"
cloudflared tunnel --url "http://127.0.0.1:${PORT}"
