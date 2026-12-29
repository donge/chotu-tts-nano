const $ = (id) => document.getElementById(id);

const VOICES = [
  ["zf_wenjing", "Wenjing 文静 · 中英双语"],
  ["zm_zheyuan", "Zheyuan 哲远 · 中英双语"],
  ["af_heart", "Heart · 美式英语"],
  ["am_adam", "Adam · 美式英语"],
  ["af_bella", "Bella · 美式英语"],
  ["af_nicole", "Nicole · 美式英语"],
  ["am_fenrir", "Fenrir · 美式英语"],
  ["am_michael", "Michael · 美式英语"],
  ["bf_emma", "Emma · 英式英语"],
  ["bm_lewis", "Lewis · 英式英语"],
];

const PRESETS = [
  ["中文", "这是一个不到五百千字节的浏览器语音模型。所有计算都在你的设备上完成，文本和声音不会上传。"],
  ["English", "This tiny speech engine runs entirely in your browser. No server, no API key, no audio ever leaves your device."],
  ["中英混读", "我们用 INT4 量化，把 909 KB 的模型压到 527 KB，同时保留自然的中英双语发音。"],
];

const worker = new Worker("./worker.js?v=2", { type: "module" });
worker.onerror = (ev) => {
  setStatus(ev.message || "Worker 加载失败", "error");
};
worker.onmessageerror = () => {
  setStatus("Worker 消息反序列化失败", "error");
};

let audioCtx = null;
let sources = [];
let nextTime = 0;
let chunks = [];
let waveBuf = new Float32Array(24000 * 20);
let waveLen = 0;

function setStatus(text, kind = "") {
  $("status-text").textContent = text;
  $("status").querySelector(".dot").className = "dot" + (kind ? ` ${kind}` : "");
}

function buildUi() {
  for (const [id, label] of VOICES) {
    const o = document.createElement("option");
    o.value = id;
    o.textContent = label;
    $("voice").append(o);
  }
  for (const [label, text] of PRESETS) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.addEventListener("click", () => {
      $("text").value = text;
    });
    $("presets").append(b);
  }
}

function ensureCtx() {
  if (!audioCtx) audioCtx = new AudioContext();
  if (audioCtx.state === "suspended") audioCtx.resume();
  return audioCtx;
}

function enqueue(pcm, sampleRate) {
  const ctx = ensureCtx();
  const buf = ctx.createBuffer(1, pcm.length, sampleRate);
  buf.getChannelData(0).set(pcm);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  const t = Math.max(ctx.currentTime + 0.05, nextTime);
  src.start(t);
  nextTime = t + buf.duration;
  sources.push(src);
  src.onended = () => {
    sources = sources.filter((s) => s !== src);
  };
}

function stopAudio() {
  for (const s of sources) {
    try {
      s.stop();
    } catch {
      /* already stopped */
    }
  }
  sources = [];
  nextTime = 0;
}

function appendWave(pcm) {
  if (waveLen + pcm.length > waveBuf.length) {
    const next = new Float32Array(Math.max(waveBuf.length * 2, waveLen + pcm.length));
    next.set(waveBuf.subarray(0, waveLen));
    waveBuf = next;
  }
  waveBuf.set(pcm, waveLen);
  waveLen += pcm.length;
}

function drawWave() {
  const canvas = $("wave");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 600;
  const h = canvas.clientHeight || 120;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "#eef0f3";
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!waveLen) return;
  const step = Math.max(1, Math.floor(waveLen / w));
  const mid = h / 2;
  const amp = (h / 2) * 0.92;
  ctx.strokeStyle = "#2563eb";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x < w; x++) {
    let lo = 0;
    let hi = 0;
    const start = x * step;
    const end = Math.min(start + step, waveLen);
    for (let i = start; i < end; i++) {
      const v = waveBuf[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const y1 = mid - hi * amp;
    const y2 = mid - lo * amp;
    ctx.moveTo(x + 0.5, y1);
    ctx.lineTo(x + 0.5, Math.max(y2, y1 + 1));
  }
  ctx.stroke();
}

function resetRun() {
  stopAudio();
  chunks = [];
  waveLen = 0;
  drawWave();
  $("m-ttfa").textContent = "—";
  $("m-xrt").textContent = "—";
  $("m-dur").textContent = "—";
  $("btn-download").disabled = true;
  $("ipa-text").textContent = "合成后显示。";
}

function synthesize() {
  const text = $("text").value.trim();
  if (!text) return;
  resetRun();
  ensureCtx();
  $("btn-synth").disabled = true;
  $("btn-stop").disabled = false;
  worker.postMessage({ type: "synthesize", text, voice: $("voice").value });
}

function stop() {
  worker.postMessage({ type: "cancel" });
  stopAudio();
  $("btn-synth").disabled = false;
  $("btn-stop").disabled = true;
}

function allPcm() {
  let n = 0;
  for (const c of chunks) n += c.length;
  const out = new Float32Array(n);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

function downloadWav() {
  const pcm = allPcm();
  if (!pcm.length) return;
  const sr = 24000;
  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const v = new DataView(buf);
  const str = (off, s) => {
    for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
  };
  str(0, "RIFF");
  v.setUint32(4, 36 + pcm.length * 2, true);
  str(8, "WAVE");
  str(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, sr, true);
  v.setUint32(28, sr * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  str(36, "data");
  v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  const url = URL.createObjectURL(new Blob([buf], { type: "audio/wav" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = "chotu-nano.wav";
  a.click();
  URL.revokeObjectURL(url);
}

worker.onmessage = (ev) => {
  const m = ev.data;
  switch (m.type) {
    case "status":
      setStatus(m.text, m.stage === "ready" ? "ready" : "");
      break;
    case "modelReady":
      $("m-size").textContent = "40 KB + 527 KiB";
      break;
    case "g2p":
      $("ipa-text").textContent = `${m.ipa}\n(${m.tokenCount} tokens)`;
      break;
    case "chunk":
      chunks.push(m.pcm);
      appendWave(m.pcm);
      enqueue(m.pcm, m.sampleRate || 24000);
      $("m-ttfa").textContent = `${m.ttfaMs.toFixed(0)} ms`;
      drawWave();
      break;
    case "done":
      $("btn-synth").disabled = false;
      $("btn-stop").disabled = true;
      $("m-xrt").textContent = `${m.xrt.toFixed(1)}× RT`;
      $("m-dur").textContent = `${m.audioSec.toFixed(2)} s`;
      $("btn-download").disabled = false;
      break;
    case "cancelled":
      $("btn-synth").disabled = false;
      $("btn-stop").disabled = true;
      break;
    case "error":
      setStatus(m.message, "error");
      $("btn-synth").disabled = false;
      $("btn-stop").disabled = true;
      break;
  }
};

$("btn-synth").addEventListener("click", synthesize);
$("btn-stop").addEventListener("click", stop);
$("btn-download").addEventListener("click", downloadWav);
$("text").addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") synthesize();
});

buildUi();
drawWave();
worker.postMessage({ type: "init" });
