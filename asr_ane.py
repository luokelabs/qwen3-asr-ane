"""Qwen3-ASR-1.7B fully on the Apple Neural Engine.

log-mel (CPU, the model's WhisperFeatureExtractor) -> audio encoder (Core AI, 8 s windows with a key mask, e17m) ->
prompt embeddings -> text decoder (Core AI, export/decoder.py, host-owned KV, ANEMLL Forge Swift bridge).
Greedy decoding; an optional draft (the previous text of the same dictation) is verified up to 63 tokens per call.
The prompt is the one mlx-audio builds for Qwen3-ASR.

Model directory layout (what scripts/download.sh fetches from luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE):
    e17m.aimodel                         audio encoder
    cai_q4m/                             chunk0..3.aimodel, head.aimodel, build.json
    embed.f16                            token embeddings, raw fp16 (151936 x 2048), memory-mapped
    config.json, generation_config.json, preprocessor_config.json, tokenizer files
"""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import BRIDGE
sys.path.insert(0, str(BRIDGE))
os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")
import coreai_bridge as B
from transformers import AutoTokenizer, WhisperFeatureExtractor
from transformers.utils import logging as _hf_logging
_hf_logging.set_verbosity_error()   # quiet the 'model of type qwen3_asr' notice when loading the tokenizer / feature extractor

HD, D, NEG = 128, 2048, np.float16(-30000)
INV = 1e6 ** (-np.arange(0, HD, 2) / HD)


def conv_len(L):   # mel frames of one chunk (<= 100) -> encoder tokens (three stride-2 convs)
    for _ in range(3):
        L = (L - 1) // 2 + 1
    return L


class Decoder:
    """Chunks with entries TS (rows per call) chained with the head in one Plan. Any entry set works: with only p64 the same
    64-row entry does prefill, decode and draft verify (one resident weight copy per chunk; extra entries cost ANE memory)."""
    def __init__(self, d):
        info = json.load(open(f"{d}/build.json")); self.CAP, NC, HP = info["CAP"], info["NCHUNK"], info["HP"]; self.TS = sorted(info["TS"])
        chunks = [B.Model(f"{d}/chunk{c}.aimodel", compute="ane") for c in range(NC)]; head = B.Model(f"{d}/head.aimodel", compute="ane")
        self._keep = [chunks, head]
        fn = {(c, T): chunks[c].function(f"{'v' if T <= 8 else 'p'}{T}") for c in range(NC) for T in self.TS}
        hf = {int(n[1:]): head.function(n) for n in head.function_names}
        self.VT = sorted(T for T in self.TS if T in hf); self.TP = max(self.TS)
        NL = sum(1 for n in fn[(0, self.TS[0])].input_names if n.startswith("k"))
        hist = {(c, a, j): fn[(c, self.TS[0])].buffer("input", f"{a}{j}") for c in range(NC) for a in "kv" for j in range(NL)}
        self.H = {k: v.np for k, v in hist.items()}; self.plans, self.body, self.bufs = {}, {}, {}
        for T in self.TS:
            io = {n: fn[(0, T)].buffer("input", n) for n in ("x", "cos", "sin", "mask")}; x = io["x"]; bind = []; new = {}
            for c in range(NC):
                f = fn[(c, T)]
                y = fn[(c + 1, T)].buffer("input", "x") if c + 1 < NC else (hf[T].buffer("input", "x") if T in hf else f.buffer("output", "y"))
                outs = {"y": y}
                for a in "kv":
                    for j in range(NL):
                        outs[f"{a}n{j}"] = new[(c, a, j)] = f.buffer("output", f"{a}n{j}")
                bind.append(f.bind({"x": x, "cos": io["cos"], "sin": io["sin"], "mask": io["mask"], **{f"{a}{j}": hist[(c, a, j)] for a in "kv" for j in range(NL)}}, outs)); x = y
            self.body[T] = B.Plan(bind); lg = None
            if T in hf:
                lg = [hf[T].buffer("output", f"l{i}") for i in range(HP)]; bind = bind + [hf[T].bind({"x": x}, {f"l{i}": b for i, b in enumerate(lg)})]
            self.plans[T] = B.Plan(bind)
            self.bufs[T] = {"io": {k: v.np for k, v in io.items()}, "y": x.np, "new": {k: v.np for k, v in new.items()}, "lg": [b.np for b in lg] if lg else None}
            self._keep.append((io, new, lg, x))
        hx = hf[1].buffer("input", "x"); hl = [hf[1].buffer("output", f"l{i}") for i in range(HP)]
        self.hplan = B.Plan([hf[1].bind({"x": hx}, {f"l{i}": b for i, b in enumerate(hl)})]); self.hx, self.hl = hx.np, [b.np for b in hl]; self._keep.append((hx, hl))

    def step(self, T, rows, start, n, head=True):
        """Run rows (n <= T) at positions start..; append their n new KV rows to the host-owned history."""
        b = self.bufs[T]; io = b["io"]; CAP = self.CAP
        io["x"][...] = 0; io["x"][0, :, 0, :n] = rows.T
        a = np.outer(np.arange(start, start + T), INV); a = np.concatenate([a, a], -1); io["cos"][...] = np.cos(a); io["sin"][...] = np.sin(a)
        m = io["mask"]; m[...] = NEG; m[:, :start] = 0
        for t in range(T): m[t, CAP:CAP + t + 1] = 0
        (self.plans if head else self.body)[T].run()
        w = min(n, CAP - start)
        for k, h in self.H.items(): h[:, start:start + w] = b["new"][k][:, :w]
        return b

    @staticmethod
    def amax(parts, t):
        v = [p[0, :, 0, t] for p in parts]; i = int(np.argmax([x.max() for x in v])); return i * v[0].shape[0] + int(np.argmax(v[i]))

    def generate(self, emb, E, eos, max_new, guess=(), start=0, ban_second=None):
        """ban_second: a token id that may not be the 2nd one generated."""
        N = emb.shape[0]; TP = self.TP; calls = 0
        for s0 in range(start, N, TP):
            n = min(TP, N - s0); b = self.step(TP, emb[s0:s0 + n], s0, n, head=False); calls += 1
        self.hx[...] = b["y"][..., n - 1:n]; self.hplan.run(); nxt = self.amax(self.hl, 0)
        out, on = [], True; limit = min(max_new, self.CAP - N - self.VT[-1])
        while nxt not in eos and len(out) < limit:
            out.append(nxt); k = len(out); p = N + k - 1
            on = on and k <= len(guess) and guess[k - 1] == nxt
            prop = list(guess[k:k + self.VT[-1] - 1])[:limit - k] if on else []
            T = next(t for t in self.VT if t >= 1 + len(prop)) if 1 + len(prop) <= self.VT[-1] else self.VT[-1]
            b = self.step(T, E[[nxt] + prop], p, 1 + len(prop)); calls += 1
            if k == 1 and ban_second is not None:
                vp = b["lg"][0].shape[1]; b["lg"][ban_second // vp][0, ban_second % vp, 0, 0] = -np.inf
            i, nxt = 0, self.amax(b["lg"], 0)
            while i < len(prop) and nxt == prop[i] and nxt not in eos:
                out.append(nxt); i += 1; nxt = self.amax(b["lg"], i)
            if prop and i < len(prop): on = False
        return out, calls


class Encoder:
    """One 8 s window: mel [1, 128, 800], km [1, 1, 1, 104] -> emb [1, 104, D] (export/encoder.py)."""
    def __init__(self, path):
        self.model = B.Model(path, compute="ane"); f = self.model.function("main")
        self.ins = {n: f.buffer("input", n) for n in ("mel", "km")}; self.out = f.buffer("output", "emb")
        self.plan = B.Plan([f.bind(self.ins, {"emb": self.out})])

    def run(self, mel, km):
        self.ins["mel"].np[...] = mel; self.ins["km"].np[...] = km; self.plan.run(); return np.array(self.out.np)


def load_encoder(md, enc=None):
    p = enc or f"{md}/e17m.aimodel"
    if not os.path.exists(p): raise FileNotFoundError(f"no {p}: the encoder is a Core AI package now, run scripts/download.sh again")
    return Encoder(p)


def load_embed(md, dec_dir):
    if os.path.exists(f"{md}/embed.f16"): return np.memmap(f"{md}/embed.f16", np.float16, "r").reshape(-1, D)   # rows read on demand
    return np.load(f"{dec_dir}/embed_fp16.npy", mmap_mode="r")


class AneASR:
    def __init__(self, md, decs=("cai_q4m",), enc=None, warm=True):
        cfg = json.load(open(f"{md}/config.json")); self.audio_id = cfg["thinker_config"]["audio_token_id"]
        self.tok = AutoTokenizer.from_pretrained(md); self.fe = WhisperFeatureExtractor.from_pretrained(md)
        self.enc = load_encoder(md, enc)
        dirs = [d if os.path.isabs(d) else f"{md}/{d}" for d in decs]
        self.decs = sorted((Decoder(d) for d in dirs), key=lambda x: x.CAP)
        self.E = load_embed(md, dirs[0])
        self.reuse, self.prev, self.enc_cache, self.enc_hits = True, None, {}, 0
        gc = json.load(open(f"{md}/generation_config.json")); e = gc.get("eos_token_id"); self.eos = set(e if isinstance(e, list) else [e])
        self.eos |= {self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
        self.asr_text = self.tok.convert_tokens_to_ids("<asr_text>")
        self.none = self.tok.encode(" None", add_special_tokens=False)[0]     # "language None<asr_text>": no speech
        if warm:
            self.transcribe(np.zeros(16000, np.float32)); self.transcribe(np.zeros(16000, np.float32), draft="你好")
            self.prev, self.enc_cache = None, {}

    def encode(self, audio):
        mel = self.fe(audio, sampling_rate=16000, return_attention_mask=True, truncation=False, padding=True, return_tensors="np")
        F_ = int(mel["attention_mask"][0].sum()); mel = mel["input_features"][0][:, :F_].astype(np.float16)
        rows = []
        for w0 in range(0, F_, 800):
            seg = mel[:, w0:w0 + 800]; L = seg.shape[1]; w = w0 // 800; hit = self.enc_cache.get(w)
            if self.reuse and L == 800 and hit is not None and np.array_equal(hit[0], seg):   # a finished 8 s window: same output
                rows.append(hit[1]); self.enc_hits += 1; continue
            x = np.zeros((1, 128, 800), np.float16); x[0, :, :L] = seg
            valid = (L // 100) * 13 + (conv_len(L % 100) if L % 100 else 0)
            km = np.full((1, 1, 1, 104), NEG, np.float16); km[..., :valid] = 0
            o = self.enc.run(x, km).reshape(104, -1)[:valid].copy(); rows.append(o)
            if L == 800: self.enc_cache[w] = (seg.copy(), o)
        return np.concatenate(rows, 0)

    def prompt(self, n_audio, language, context):
        sys_c = f"{context}\n" if context else ""; pre = f"language {language}<asr_text>" if language else ""
        s = (f"<|im_start|>system\n{sys_c}<|im_end|>\n<|im_start|>user\n<|audio_start|>{'<|audio_pad|>' * n_audio}<|audio_end|><|im_end|>\n"
             f"<|im_start|>assistant\n{pre}")
        return np.array(self.tok.encode(s))

    def transcribe(self, audio, context="", language="Chinese", draft="", max_tokens=512):
        """audio: float32 mono 16 kHz. draft: the previous text of the same dictation (only changes speed, not the result).
        language="": the model decides. With a context (hot words) as well it can take speech for silence and answer
        "language None", so that answer is not allowed then."""
        t0 = time.perf_counter(); self.enc_hits = 0; af = self.encode(np.asarray(audio, np.float32)); t1 = time.perf_counter()
        ids = self.prompt(af.shape[0], language, context); emb = self.E[ids].copy(); pos = np.where(ids == self.audio_id)[0]
        k = min(len(pos), af.shape[0]); emb[pos[:k]] = af[:k]
        guess = self.tok.encode(draft, add_special_tokens=False) if draft else []
        need = len(ids) + max(len(guess) + 16, 64)
        dec = next((d for d in self.decs if need + 8 <= d.CAP), self.decs[-1])
        start = 0     # prompt rows identical to the previous call's (same decoder): their KV is still in the history buffers
        if self.reuse and self.prev is not None and self.prev[0] is dec:
            pe = self.prev[1]; m = min(len(pe), len(emb) - 1); eq = np.all(pe[:m] == emb[:m], axis=1)
            start = m if eq.all() else int(np.argmin(eq))
        self.prev = (dec, emb)
        out, calls = dec.generate(emb, self.E, self.eos, max_tokens, guess, start, self.none if context and not language else None)
        t2 = time.perf_counter()
        if not language and self.asr_text in out: out = out[out.index(self.asr_text) + 1:]   # drop the "language X<asr_text>" the model adds
        return {"text": self.tok.decode(out, skip_special_tokens=True).strip(), "enc_ms": round((t1 - t0) * 1000, 1), "enc_hits": self.enc_hits,
                "ms": round((t2 - t0) * 1000, 1), "prompt_tok": int(len(ids)), "gen_tok": len(out), "calls": calls, "cap": dec.CAP, "reused_rows": start}
