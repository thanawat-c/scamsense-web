const RISK_KEYWORDS = [
  "สถานีตำรวจ", "พัสดุผิดกฎหมาย", "อายัดบัญชี", "ยืนยันตัวตน",
  "กรมสรรพากร", "หมายจับ", "โอนเงิน", "ผิดกฎหมาย", "ตำรวจ",
  "อายัด", "บัญชี", "ธนาคาร", "พัสดุ", "ศาล", "คดี", "รหัส", "OTP",
  "รางวัลเงินสด", "ค่าธรรมเนียม", "ถูกแฮ็ก", "โอนออก", "เรื่องด่วน",
  "ยืมเงิน", "แอดไลน์", "ฝ่ายกฎหมาย", "ค้างชำระ", "ทุจริต"
];

const HISTORY_KEY = "scamsense_history_v1";

let selectedFile = null;
let selectedWindow = "15 วินาที";
let currentObjectUrl = null;
let mediaRecorder = null;
let audioChunks = [];
let recTimerId = null;
let recSeconds = 0;
let historyItems = [];

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, m => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[m]));
}

function highlightText(text, isRisky) {
  const safe = escapeHtml(text);
  const sorted = [...RISK_KEYWORDS].sort((a, b) => b.length - a.length);
  const escapedKws = sorted.map(k => k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const regex = new RegExp("(" + escapedKws.join("|") + ")", "g");
  const cls = isRisky
    ? "bg-red-100 text-red-800 border border-red-200 px-1.5 py-0.5 rounded font-semibold"
    : "bg-zinc-200/80 text-zinc-800 px-1.5 py-0.5 rounded font-medium";
  return safe.replace(regex, `<span class="${cls}">$1</span>`);
}

function showError(msg) {
  const el = document.getElementById("error-banner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
}

function switchTab(tab) {
  showError("");
  const tabAudio = document.getElementById("tab-audio");
  const tabText = document.getElementById("tab-text");
  const panelAudio = document.getElementById("panel-audio");
  const panelText = document.getElementById("panel-text");
  if (tab === "audio") {
    tabAudio.className = "py-2 px-3 text-sm font-semibold rounded-md transition-all bg-white text-zinc-950 shadow-sm";
    tabText.className = "py-2 px-3 text-sm font-medium rounded-md transition-all text-zinc-500 hover:text-zinc-900";
    panelAudio.classList.remove("hidden");
    panelText.classList.add("hidden");
  } else {
    tabText.className = "py-2 px-3 text-sm font-semibold rounded-md transition-all bg-white text-zinc-950 shadow-sm";
    tabAudio.className = "py-2 px-3 text-sm font-medium rounded-md transition-all text-zinc-500 hover:text-zinc-900";
    panelText.classList.remove("hidden");
    panelAudio.classList.add("hidden");
  }
}

function selectWindow(btn) {
  selectedWindow = btn.dataset.val;
  document.querySelectorAll(".win-btn").forEach(b => {
    b.className = "win-btn py-2 px-2 text-xs font-medium rounded-lg border border-zinc-200 bg-white text-zinc-700 hover:border-zinc-400 transition";
  });
  btn.className = "win-btn py-2 px-2 text-xs font-semibold rounded-lg border border-zinc-900 bg-zinc-900 text-white transition";
}

function renderIdle() {
  const card = document.getElementById("result-card");
  card.className = "bg-white border border-zinc-200 rounded-xl shadow-sm p-6 min-h-[248px] flex flex-col justify-center";
  card.innerHTML = `
    <div class="text-center py-6">
      <div class="text-sm font-semibold text-zinc-900">รอรับข้อมูลเพื่อตรวจสอบ</div>
      <p class="text-xs text-zinc-500 mt-1">เลือกไฟล์เสียง บันทึกเสียง หรือพิมพ์ข้อความทางด้านซ้าย แล้วกดปุ่มวิเคราะห์</p>
    </div>`;
  const tbox = document.getElementById("transcript-box");
  tbox.className = "flex-1 rounded-lg bg-zinc-50 border border-zinc-200 p-4 text-sm leading-relaxed text-zinc-400 break-words";
  tbox.textContent = "ยังไม่มีข้อความสำหรับวิเคราะห์...";
  document.getElementById("transcript-hint").textContent = "แสดงข้อความที่ถอดได้พร้อมคำเฝ้าระวัง";
}

function renderReady(name) {
  const card = document.getElementById("result-card");
  card.className = "bg-white border border-blue-200 border-l-4 border-l-blue-600 rounded-xl shadow-sm p-6 min-h-[248px] flex flex-col justify-center";
  card.innerHTML = `
    <div>
      <span class="inline-block px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-blue-50 text-blue-700 border border-blue-200 mb-3">
        พร้อมตรวจสอบ • READY
      </span>
      <div class="text-base font-semibold text-zinc-900 break-all">${escapeHtml(name)}</div>
      <p class="text-xs text-zinc-500 mt-1.5">กดปุ่ม <b class="text-zinc-800">วิเคราะห์สายสนทนา</b> เพื่อเริ่มถอดเสียงและประเมินความเสี่ยง</p>
    </div>`;
  const tbox = document.getElementById("transcript-box");
  tbox.className = "flex-1 rounded-lg bg-zinc-50 border border-zinc-200 p-4 text-sm leading-relaxed text-zinc-400 break-words";
  tbox.textContent = "รอผลลัพธ์จากการถอดเสียง...";
}

function renderLoading(label) {
  const card = document.getElementById("result-card");
  card.className = "bg-white border border-zinc-200 rounded-xl shadow-sm p-6 min-h-[248px] flex flex-col justify-center";
  card.innerHTML = `
    <div class="flex items-center gap-4">
      <div class="spinner shrink-0"></div>
      <div>
        <div class="text-sm font-semibold text-zinc-900">กำลังประมวลผล...</div>
        <p class="text-xs text-zinc-500 mt-0.5">${escapeHtml(label)}</p>
      </div>
    </div>`;
  const tbox = document.getElementById("transcript-box");
  tbox.className = "flex-1 rounded-lg bg-zinc-50 border border-zinc-200 p-4 space-y-2.5";
  tbox.innerHTML = `
    <div class="h-3 bg-zinc-200 rounded w-11/12 animate-pulse"></div>
    <div class="h-3 bg-zinc-200 rounded w-9/12 animate-pulse"></div>
    <div class="h-3 bg-zinc-200 rounded w-6/12 animate-pulse"></div>`;
}

function renderResult(data) {
  if (data.empty) {
    const card = document.getElementById("result-card");
    card.className = "bg-white border border-zinc-200 rounded-xl shadow-sm p-6 min-h-[248px] flex flex-col justify-center text-center";
    card.innerHTML = `
      <div class="text-sm font-semibold text-zinc-900">ไม่พบเสียงพูดในไฟล์ที่เลือก</div>
      <p class="text-xs text-zinc-500 mt-1">กรุณาตรวจสอบไมโครโฟนหรือลองเลือกไฟล์เสียงอื่น</p>`;
    const tbox = document.getElementById("transcript-box");
    tbox.className = "flex-1 rounded-lg bg-zinc-50 border border-zinc-200 p-4 text-sm leading-relaxed text-zinc-400 break-words";
    tbox.textContent = "ไม่พบเสียงพูดในคลิปที่เลือก...";
    document.getElementById("transcript-hint").textContent = "แสดงข้อความที่ถอดได้พร้อมคำเฝ้าระวัง";
    return;
  }

  const scam = Number(data.scam_prob);
  const normal = Number(data.normal_prob);
  let topBorder, badgeCls, badgeText, headline, scoreColor, mainScore, isRisky, adviceHtml;

  if (scam >= 65) {
    topBorder = "border-red-200 border-t-4 border-t-red-600";
    badgeCls = "bg-red-50 text-red-700 border-red-200";
    badgeText = "สายมิจฉาชีพ • HIGH RISK";
    headline = "แจ้งเตือน: พบพฤติกรรมมิจฉาชีพ";
    scoreColor = "text-red-600";
    mainScore = scam.toFixed(1) + "%";
    isRisky = true;
    adviceHtml = `
      <div class="mt-4 rounded-lg border border-red-200 bg-red-50/80 px-3.5 py-2.5 text-xs text-red-900 space-y-1">
        <div class="font-bold text-red-800">คำแนะนำการรับมือทันที:</div>
        <ul class="list-disc pl-4 space-y-0.5 text-red-800/90">
          <li><b>ห้ามโอนเงิน</b> ห้ามบอกรหัส OTP เลขบัตรประชาชน หรือกดลิงก์ใดๆ</li>
          <li><b>วางสายทันที</b> แล้วโทรตรวจสอบกับเบอร์ทางการของหน่วยงานนั้นเอง</li>
          <li>หากสงสัยหรือได้รับความเสียหาย โทรแจ้งศูนย์ <b>AOC 1441</b> (ตลอด 24 ชม.)</li>
        </ul>
      </div>`;
  } else if (scam >= 35) {
    topBorder = "border-amber-200 border-t-4 border-t-amber-500";
    badgeCls = "bg-amber-50 text-amber-800 border-amber-200";
    badgeText = "น่าสงสัย / ก้ำกึ่ง • SUSPICIOUS";
    headline = "ควรเฝ้าระวัง: บทสนทนามีลักษณะก้ำกึ่ง";
    scoreColor = "text-amber-600";
    mainScore = scam.toFixed(1) + "%";
    isRisky = true;
    adviceHtml = `
      <div class="mt-4 rounded-lg border border-amber-200 bg-amber-50/80 px-3.5 py-2.5 text-xs text-amber-900">
        <span class="font-bold">ข้อควรระวัง:</span> ควรวางสายแล้วตรวจสอบข้อมูลผ่านช่องทางทางการของหน่วยงานก่อนดำเนินการใดๆ และหลีกเลี่ยงการให้ข้อมูลส่วนตัวระหว่างสนทนา
      </div>`;
  } else {
    topBorder = "border-emerald-200 border-t-4 border-t-emerald-600";
    badgeCls = "bg-emerald-50 text-emerald-700 border-emerald-200";
    badgeText = "สายปลอดภัย • NORMAL";
    headline = "สายสนทนาปกติ ไม่พบความเสี่ยง";
    scoreColor = "text-emerald-600";
    mainScore = normal.toFixed(1) + "%";
    isRisky = false;
    adviceHtml = "";
  }

  const categoryHtml = data.scam_category
    ? `<div class="mb-4 inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-zinc-100 border border-zinc-200 text-xs text-zinc-700">
         <span class="text-zinc-500">ประเภทมุกที่เข้าข่าย:</span>
         <span class="font-semibold text-zinc-900">${escapeHtml(data.scam_category)}</span>
       </div>`
    : "";

  const card = document.getElementById("result-card");
  card.className = `bg-white border ${topBorder} rounded-xl shadow-sm p-6 min-h-[248px] flex flex-col justify-between`;
  card.innerHTML = `
    <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
      <span class="px-2.5 py-0.5 rounded-full text-[11px] font-bold border ${badgeCls}">${badgeText}</span>
      <span class="text-xs text-zinc-500">
        ${escapeHtml(data.meta)} &bull; ประมวลผล <b class="text-zinc-900 font-mono-num">${Number(data.elapsed).toFixed(2)}s</b>
      </span>
    </div>
    <div class="flex flex-wrap items-baseline justify-between gap-3 ${data.scam_category ? "mb-2.5" : "mb-5"}">
      <h2 class="text-lg sm:text-xl font-bold text-zinc-950">${headline}</h2>
      <div class="text-3xl font-extrabold font-mono-num ${scoreColor}">${mainScore}</div>
    </div>
    ${categoryHtml}
    <div class="bg-zinc-50 border border-zinc-200 rounded-lg p-3.5 space-y-3">
      <div>
        <div class="flex justify-between text-xs mb-1">
          <span class="font-medium text-zinc-700">ความเสี่ยงมิจฉาชีพ (Scam)</span>
          <span class="font-semibold text-red-600 font-mono-num">${scam.toFixed(2)}%</span>
        </div>
        <div class="w-full h-1.5 bg-zinc-200 rounded-full overflow-hidden">
          <div class="h-full bg-red-600 rounded-full transition-all duration-500" style="width:${scam}%"></div>
        </div>
      </div>
      <div>
        <div class="flex justify-between text-xs mb-1">
          <span class="font-medium text-zinc-700">สายสนทนาปกติ (Normal)</span>
          <span class="font-semibold text-emerald-600 font-mono-num">${normal.toFixed(2)}%</span>
        </div>
        <div class="w-full h-1.5 bg-zinc-200 rounded-full overflow-hidden">
          <div class="h-full bg-emerald-600 rounded-full transition-all duration-500" style="width:${normal}%"></div>
        </div>
      </div>
    </div>${adviceHtml}`;

  const tbox = document.getElementById("transcript-box");
  tbox.className = "flex-1 rounded-lg bg-zinc-50 border border-zinc-200 p-4 text-[15px] leading-relaxed text-zinc-900 break-words";
  tbox.innerHTML = `“${highlightText(data.transcript, isRisky)}”`;
  document.getElementById("transcript-hint").textContent = isRisky
    ? "ไฮไลต์สีแดง = คำที่พบบ่อยในสายมิจฉาชีพ"
    : "ไฮไลต์สีเทา = คำเฝ้าระวัง แต่บริบทโดยรวมปลอดภัย";
}

function revokeCurrentObjectUrl() {
  if (currentObjectUrl) {
    URL.revokeObjectURL(currentObjectUrl);
    currentObjectUrl = null;
  }
}

function setSelectedAudioFile(file) {
  showError("");
  revokeCurrentObjectUrl();
  selectedFile = file;
  currentObjectUrl = URL.createObjectURL(file);
  document.getElementById("audio-player").src = currentObjectUrl;
  document.getElementById("audio-filename").textContent = file.name;
  document.getElementById("audio-preview-box").classList.remove("hidden");
  renderReady(file.name);
}

function clearAudio() {
  revokeCurrentObjectUrl();
  selectedFile = null;
  document.getElementById("file-input").value = "";
  document.getElementById("audio-player").src = "";
  document.getElementById("audio-preview-box").classList.add("hidden");
  renderIdle();
}

function clearText() {
  showError("");
  document.getElementById("text-input").value = "";
  renderIdle();
}

async function toggleRecording() {
  showError("");
  const btn = document.getElementById("btn-record");
  const label = document.getElementById("rec-label");
  const dot = document.getElementById("rec-indicator");
  const timerEl = document.getElementById("rec-timer");

  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioChunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) audioChunks.push(e.data);
    };
    mediaRecorder.onstop = () => {
      clearInterval(recTimerId);
      stream.getTracks().forEach(t => t.stop());
      const mime = mediaRecorder.mimeType || "audio/webm";
      const ext = mime.includes("mp4") ? "m4a" : "webm";
      const blob = new Blob(audioChunks, { type: mime });
      const file = new File([blob], `recorded_call.${ext}`, { type: mime });
      btn.className = "w-full sm:w-auto inline-flex items-center justify-center gap-2 px-3.5 py-2 text-sm font-medium rounded-lg bg-white border border-zinc-300 text-zinc-800 hover:bg-red-50 hover:border-red-300 hover:text-red-700 transition";
      label.textContent = "บันทึกเสียงพูด";
      dot.classList.remove("rec-dot");
      timerEl.classList.add("hidden");
      setSelectedAudioFile(file);
    };
    mediaRecorder.start();
    recSeconds = 0;
    btn.className = "w-full sm:w-auto inline-flex items-center justify-center gap-2 px-3.5 py-2 text-sm font-semibold rounded-lg bg-red-600 border border-red-600 text-white hover:bg-red-700 transition";
    label.textContent = "หยุดบันทึก";
    dot.classList.add("rec-dot");
    timerEl.classList.remove("hidden");
    timerEl.textContent = "กำลังบันทึก... 00:00";
    recTimerId = setInterval(() => {
      recSeconds++;
      const m = String(Math.floor(recSeconds / 60)).padStart(2, "0");
      const s = String(recSeconds % 60).padStart(2, "0");
      timerEl.textContent = `กำลังบันทึก... ${m}:${s}`;
    }, 1000);

    const card = document.getElementById("result-card");
    card.className = "bg-red-50/70 border border-red-200 rounded-xl shadow-sm p-6 min-h-[248px] flex flex-col justify-center text-center";
    card.innerHTML = `
      <div class="inline-flex items-center justify-center gap-2.5 mb-1.5">
        <span class="w-2.5 h-2.5 rounded-full bg-red-600 rec-dot"></span>
        <span class="text-sm font-semibold text-red-900">กำลังบันทึกเสียงผ่านไมโครโฟน...</span>
      </div>
      <p class="text-xs text-red-700/80">พูดบทสนทนาที่ต้องการวิเคราะห์ แล้วกดปุ่มหยุดบันทึกเมื่อเสร็จสิ้น</p>`;
  } catch (err) {
    showError("ไม่สามารถเข้าถึงไมโครโฟนได้ กรุณาเปิดผ่าน http://localhost:8000 หรือ HTTPS และอนุญาตสิทธิ์ไมโครโฟน");
  }
}

async function analyzeAudio() {
  showError("");
  if (!selectedFile) {
    showError("กรุณาเลือกไฟล์เสียง ลากไฟล์มาวาง หรือบันทึกเสียงก่อนกดวิเคราะห์");
    return;
  }
  const btn = document.getElementById("btn-analyze-audio");
  btn.disabled = true;
  btn.textContent = "กำลังวิเคราะห์...";
  renderLoading(`ถอดเสียง (${selectedWindow}) ด้วย Thonburian Whisper Medium และประเมินความเสี่ยง`);

  try {
    const fd = new FormData();
    fd.append("clip_option", selectedWindow);
    fd.append("file", selectedFile);

    const res = await fetch("/api/analyze_audio", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "เกิดข้อผิดพลาดในการวิเคราะห์เสียง");
    renderResult(data);
    if (!data.empty) {
      saveHistory({ ...data, source: selectedFile.name });
    }
  } catch (err) {
    showError(err.message);
    renderIdle();
  } finally {
    btn.disabled = false;
    btn.textContent = "วิเคราะห์สายสนทนา";
  }
}

async function analyzeText() {
  showError("");
  const text = document.getElementById("text-input").value.trim();
  if (!text) {
    showError("กรุณาพิมพ์หรือวางข้อความบทสนทนาก่อนกดวิเคราะห์");
    return;
  }
  const btn = document.getElementById("btn-analyze-text");
  btn.disabled = true;
  btn.textContent = "กำลังวิเคราะห์...";
  renderLoading("กำลังประเมินข้อความด้วย WangchanBERTa");

  try {
    const res = await fetch("/api/analyze_text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "เกิดข้อผิดพลาดในการวิเคราะห์ข้อความ");
    renderResult(data);
    saveHistory({ ...data, source: "ข้อความที่พิมพ์" });
  } catch (err) {
    showError(err.message);
    renderIdle();
  } finally {
    btn.disabled = false;
    btn.textContent = "วิเคราะห์ข้อความ";
  }
}

function loadHistory() {
  try {
    historyItems = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    if (!Array.isArray(historyItems)) historyItems = [];
  } catch {
    historyItems = [];
  }
  renderHistory();
}

function saveHistory(entry) {
  const now = new Date();
  const timeStr = now.toLocaleTimeString("th-TH", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  historyItems.unshift({
    source: entry.source || "ไม่ระบุแหล่งที่มา",
    meta: entry.meta,
    elapsed: entry.elapsed,
    scam_prob: entry.scam_prob,
    normal_prob: entry.normal_prob,
    scam_category: entry.scam_category || null,
    transcript: entry.transcript,
    time: timeStr
  });
  historyItems = historyItems.slice(0, 8);
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(historyItems));
  } catch {}
  renderHistory();
}

function clearHistory() {
  historyItems = [];
  try {
    localStorage.removeItem(HISTORY_KEY);
  } catch {}
  renderHistory();
}

function viewHistoryItem(idx) {
  const item = historyItems[idx];
  if (!item) return;
  showError("");
  renderResult(item);
  document.getElementById("result-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderHistory() {
  const card = document.getElementById("history-card");
  const list = document.getElementById("history-list");
  if (!historyItems.length) {
    card.classList.add("hidden");
    list.innerHTML = "";
    return;
  }
  card.classList.remove("hidden");
  list.innerHTML = historyItems.map((item, idx) => {
    const scam = Number(item.scam_prob);
    const badge = scam >= 65
      ? `<span class="px-2 py-0.5 rounded-full text-[10px] font-bold bg-red-50 text-red-700 border border-red-200 font-mono-num">SCAM ${scam.toFixed(1)}%</span>`
      : scam >= 35
      ? `<span class="px-2 py-0.5 rounded-full text-[10px] font-bold bg-amber-50 text-amber-800 border border-amber-200 font-mono-num">ก้ำกึ่ง ${scam.toFixed(1)}%</span>`
      : `<span class="px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-50 text-emerald-700 border border-emerald-200 font-mono-num">ปกติ ${Number(item.normal_prob).toFixed(1)}%</span>`;
    return `
      <button type="button" onclick="viewHistoryItem(${idx})"
        class="w-full flex items-center justify-between gap-3 px-3 py-2 rounded-lg border border-zinc-200 bg-zinc-50/50 hover:border-zinc-400 hover:bg-zinc-50 transition text-left">
        <div class="min-w-0 flex-1">
          <div class="flex items-center gap-2">
            <span class="text-xs font-semibold text-zinc-800 truncate">${escapeHtml(item.source)}</span>
            <span class="text-[10px] text-zinc-400 shrink-0">${escapeHtml(item.meta)} &bull; ${escapeHtml(item.time)}</span>
          </div>
          <div class="text-[11px] text-zinc-500 truncate mt-0.5">${escapeHtml(item.transcript)}</div>
        </div>
        <div class="shrink-0">${badge}</div>
      </button>`;
  }).join("");
}

function initEventListeners() {
  document.getElementById("file-input").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (!f) return;
    setSelectedAudioFile(f);
  });

  const dropZone = document.getElementById("drop-zone");
  ["dragenter", "dragover"].forEach(evt => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("border-zinc-900", "bg-zinc-100");
    });
  });
  ["dragleave", "drop"].forEach(evt => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("border-zinc-900", "bg-zinc-100");
    });
  });
  dropZone.addEventListener("drop", (e) => {
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (!f) return;
    const validExt = /\.(m4a|wav|mp3|webm|ogg|aac|flac)$/i.test(f.name);
    if (!f.type.startsWith("audio/") && !validExt) {
      showError("กรุณาลากเฉพาะไฟล์เสียงที่รองรับ (.m4a, .wav, .mp3, .webm, .ogg)");
      return;
    }
    setSelectedAudioFile(f);
  });
}

initEventListeners();
loadHistory();
