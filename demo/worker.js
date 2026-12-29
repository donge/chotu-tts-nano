// Web Worker: wasm init, bilingual G2P, streaming INT4 inference.
import initWasm, { WasmChotuEngine } from "./vendor/chotu_tts_core.js?v=2";
import { BilingualG2P, decodeLexicon } from "./g2p.js?v=2";

const MODEL = "./models/chotu_v0_3_stream_i4g32_f16v.ctts";
const MODEL_LABEL = "527 KiB INT4 g32 + f16 · 40 KB Zig WASM";

let wasmReady = false;
let g2p = null;
let engine = null;
let voiceCache = {};
let cancelSeq = 0;

function status(stage, text) {
  postMessage({ type: "status", stage, text });
}

async function ensureInit() {
  if (!wasmReady) {
    status("loading", "初始化 Zig WASM SIMD 引擎…");
    await initWasm({
      module_or_path: new URL("./vendor/chotu_tts_core_bg.wasm", import.meta.url),
    });
    wasmReady = true;
  }
  if (!g2p) {
    status("loading", "加载中英双语 G2P 词典…");
    const [vocab, zhTable, enLexBuf] = await Promise.all([
      fetch("./models/vocab.json").then((r) => r.json()),
      fetch("./data/zh_pinyin_ipa.json").then((r) => r.json()),
      fetch("./data/en_lexicon.clex").then((r) => {
        if (!r.ok) throw new Error(`en_lexicon.clex: ${r.status}`);
        return r.arrayBuffer();
      }),
    ]);
    g2p = new BilingualG2P(vocab, zhTable, decodeLexicon(enLexBuf));
  }
  if (!engine) {
    status("loading", `加载模型 ${MODEL_LABEL}…`);
    const t0 = performance.now();
    const buf = await fetch(MODEL).then((r) => {
      if (!r.ok) throw new Error(`${MODEL}: ${r.status}`);
      return r.arrayBuffer();
    });
    engine = new WasmChotuEngine(new Uint8Array(buf));
    postMessage({
      type: "modelReady",
      loadMs: performance.now() - t0,
      simd: WasmChotuEngine.isSimdEnabled(),
      label: MODEL_LABEL,
    });
  }
}

async function getVoice(id) {
  if (!voiceCache[id]) {
    const buf = await fetch(`./models/voices/${id}.bin`).then((r) => {
      if (!r.ok) throw new Error(`voice ${id}: ${r.status}`);
      return r.arrayBuffer();
    });
    voiceCache[id] = new Float32Array(buf);
  }
  return voiceCache[id];
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === "init") {
      await ensureInit();
      status("ready", "就绪 · 浏览器本地实时合成");
      return;
    }
    if (msg.type === "cancel") {
      cancelSeq += 1;
      return;
    }
    if (msg.type !== "synthesize") return;

    const mySeq = ++cancelSeq;
    await ensureInit();
    const voice = await getVoice(msg.voice || "zf_wenjing");

    const t0 = performance.now();
    const { ipa, ids } = g2p.ids(msg.text || "");
    if (ids.length <= 2) {
      postMessage({ type: "error", message: "请输入中文或英文文本。" });
      return;
    }
    postMessage({ type: "g2p", ipa, tokenCount: ids.length });

    engine.reset();
    const CHUNK = 8;
    const LOOKAHEAD = 8;
    let pos = 0;
    let chunkIdx = 0;
    let ttfaMs = 0;
    let totalSamples = 0;

    while (pos < ids.length) {
      if (mySeq !== cancelSeq) {
        postMessage({ type: "cancelled" });
        return;
      }
      const commit = Math.min(CHUNK, ids.length - pos);
      const end = Math.min(ids.length, pos + commit + LOOKAHEAD);
      const win = Uint32Array.from(ids.slice(pos, end));
      const pcm = engine.step(win, voice, commit);
      if (chunkIdx === 0) ttfaMs = performance.now() - t0;
      totalSamples += pcm.length;
      postMessage(
        {
          type: "chunk",
          pcm,
          chunkIdx,
          ttfaMs,
          progress: Math.min(1, (pos + commit) / ids.length),
          sampleRate: 24000,
        },
        [pcm.buffer],
      );
      pos += commit;
      chunkIdx += 1;
    }

    const totalMs = performance.now() - t0;
    const audioSec = totalSamples / 24000;
    postMessage({
      type: "done",
      ttfaMs,
      totalMs,
      audioSec,
      xrt: audioSec / Math.max(totalMs / 1000, 1e-4),
      totalSamples,
    });
  } catch (err) {
    postMessage({ type: "error", message: String(err?.message || err) });
  }
};
