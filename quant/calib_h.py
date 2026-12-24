"""Hessians H = X^T X / n of every decoder linear's input, for GPTQ (quant/quant4.py).

    quant/calib_h.py <source model dir> <encoder .aimodel> <calib dir> <out.pt>     env X0ONLY=1: only the prompts

Teacher-forced ASR prompts: the real prompt with the encoder output of the calibration audio (Core AI on the ANE), the
reference text and <|im_end|>. fp32 torch forward of the source 8-bit weights (dequantized), the same math as the export.
Also saves the layer-0 inputs as <out>_x0.pt (quant/q4sim.py replays them).
"""
import sys, os, json, wave, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer, WhisperFeatureExtractor
from safetensors.torch import load_file
import asr_ane

torch.set_grad_enabled(False); torch.set_num_threads(8)
md, enc, cdir, out = sys.argv[1:5]
a = asr_ane.AneASR.__new__(asr_ane.AneASR)        # only the encoder and the prompt builder
a.tok = AutoTokenizer.from_pretrained(md); a.fe = WhisperFeatureExtractor.from_pretrained(md)
a.enc = asr_ane.load_encoder(md, enc); a.reuse, a.enc_cache, a.enc_hits = False, {}, 0
audio_id = json.load(open(f"{md}/config.json"))["thinker_config"]["audio_token_id"]
cfg = json.load(open(f"{md}/config.json"))["thinker_config"]["text_config"]
D, NH, NKV, HD, NL, EPS = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["num_hidden_layers"], cfg["rms_norm_eps"]
SD = {}
for f in sorted(os.listdir(md)):
    if f.endswith(".safetensors"): SD.update({k: v for k, v in load_file(f"{md}/{f}").items() if not k.startswith("audio_tower")})


def deq(p):
    w = SD[p + ".weight"].numpy().view(np.uint8).astype(np.float32); s = SD[p + ".scales"].float().numpy(); b = SD[p + ".biases"].float().numpy()
    o, i = w.shape; g = i // s.shape[1]
    return torch.from_numpy((w.reshape(o, -1, g) * s[..., None] + b[..., None]).reshape(o, i)).half().float()


E = deq("model.embed_tokens")
def rms(x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w
end = a.tok.convert_tokens_to_ids("<|im_end|>")
X = []
for r in map(json.loads, open(f"{cdir}/calib.jsonl")):
    with wave.open(f"{cdir}/{r['id']}.wav") as w: pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    af = a.encode(pcm); ids = a.prompt(af.shape[0], "Chinese", ""); txt = a.tok.encode(r["text"], add_special_tokens=False)
    ids = np.concatenate([ids, txt, [end]]); x = E[ids].clone(); pos = np.where(ids == audio_id)[0]; x[pos] = torch.from_numpy(af.astype(np.float32))
    X.append(x)
print(json.dumps({"seqs": len(X), "tokens": sum(len(x) for x in X)}), flush=True)
torch.save(X, out.replace(".pt", "_x0.pt"))
if os.environ.get("X0ONLY"): sys.exit(0)
inv = 1e6 ** (-torch.arange(0, HD, 2).float() / HD)
H, n = {}, sum(len(x) for x in X)
def acc(name, t): H[name] = H.get(name, 0) + t.T @ t / n
for i in range(NL):
    p = f"model.layers.{i}."; W = {k: deq(p + k) for k in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")}
    g = lambda k: SD[p + k].float()
    for j, x in enumerate(X):
        T = len(x); h = rms(x, g("input_layernorm.weight")); acc(f"L{i}.q", h)
        q = rms((h @ W["self_attn.q_proj"].T).reshape(T, NH, HD), g("self_attn.q_norm.weight")); k = rms((h @ W["self_attn.k_proj"].T).reshape(T, NKV, HD), g("self_attn.k_norm.weight"))
        v = (h @ W["self_attn.v_proj"].T).reshape(T, NKV, HD)
        ang = torch.outer(torch.arange(T).float(), inv); c, s = torch.cat([ang, ang], -1).cos()[:, None], torch.cat([ang, ang], -1).sin()[:, None]
        rope = lambda t: t * c + torch.cat([-t[..., HD // 2:], t[..., :HD // 2]], -1) * s
        q, k = rope(q), rope(k)
        o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1).repeat_interleave(NH // NKV, 0), v.transpose(0, 1).repeat_interleave(NH // NKV, 0), is_causal=True)
        o = o.transpose(0, 1).reshape(T, NH * HD); acc(f"L{i}.o", o); x = x + o @ W["self_attn.o_proj"].T
        h = rms(x, g("post_attention_layernorm.weight")); acc(f"L{i}.g", h)
        m = F.silu(h @ W["mlp.gate_proj"].T) * (h @ W["mlp.up_proj"].T); acc(f"L{i}.dn", m); X[j] = x + m @ W["mlp.down_proj"].T
    for a2 in ("k", "v"): H[f"L{i}.{a2}"] = H[f"L{i}.q"]     # q, k, v share the input
    H[f"L{i}.u"] = H[f"L{i}.g"]
    print(json.dumps({"layer": i, "maxabs": round(float(max(x.abs().max() for x in X)))}), flush=True)
for x in X: acc("head.0", rms(x, SD["model.norm.weight"].float()))
for j in (1, 2, 3): H[f"head.{j}"] = H["head.0"]
torch.save(H, out); print(json.dumps({"saved": out, "n": len(H)}))
