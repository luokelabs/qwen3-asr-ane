"""Qwen3-ASR-1.7B audio encoder -> Core AI (.aimodel, fp16 or palettized) for the ANE: one 8 s window (8 x 100 mel frames -> 104 tokens).

    export/encoder.py <source model dir> <out.aimodel> [mel.npy]      also prints the error vs torch fp32 and the ANE time
    env QUANT=<weights.npz>    use these already quantized matrices (4 / 6 / 8 bits, from quant/unpack_encoder.py) and store
                               them exactly as LUTs: 229 MB instead of 635. Released together with the k8mx decoder only.

Function `main`: inputs mel [1, 128, 800] (log-mel, zero-padded like mlx-audio pads the last chunk) and an additive key mask
km [1, 1, 1, 104] (0 for valid tokens, -30000 for padding), so windows shorter than 8 s give the same result as the original
model; output emb [1, 104, 2048].

Layout (1, D, 1, T) with 1x1 convolutions, like the decoder. Two rewrites keep fp16 accurate on the ANE:
  GELU       the ANE's erf/tanh GELU is ~4% off per op, ~20% over the 24 layers. x * sigmoid(1.5957691 (x + 0.044715 x^3)),
             with the sigmoid's argument clamped to |x| <= 6 so the cube and the exponential stay in range.
  LayerNorm  divided by max|x| first, so x*x stays in range. Write it as amax + 1e-3: with amax.clamp_min(1e-3) the offline
             ANE compile (xcrun coreai-build) produces no ANE program and still exits 0.
"""
import json, math, os, re, shutil, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file

md, out = sys.argv[1], Path(sys.argv[2])
cfg = json.load(open(f"{md}/config.json"))["thinker_config"]["audio_config"]
D, H, L = cfg["d_model"], cfg["encoder_attention_heads"], cfg["encoder_layers"]
HD, NCH, TOK = D // H, 8, 13          # 8 blocks of 1 s, 13 tokens each
T = NCH * TOK
W = {}
for f in sorted(os.listdir(md)):
    if f.endswith(".safetensors"):
        W.update({k[len("audio_tower."):]: v.float() for k, v in load_file(f"{md}/{f}").items() if k.startswith("audio_tower.")})
EXACT = False                         # True: the original erf GELU, for the fp32 reference


def gelu(x):
    if EXACT: return F.gelu(x)
    c = x.clamp(-6, 6); return x / (1 + torch.exp(-c * (1.5957691 + 0.0713242 * c * c)))


def conv(name, w, **kw):
    m = nn.Conv2d(w.shape[1], w.shape[0], w.shape[-1], bias=name + ".bias" in W, **kw); m.weight = nn.Parameter(w, False)
    if m.bias is not None: m.bias = nn.Parameter(W[name + ".bias"], False)
    return m


def lin(name): return conv(name, W[name + ".weight"][:, :, None, None])
def down(name): return conv(name, W[name + ".weight"].permute(0, 3, 1, 2).contiguous(), stride=2, padding=1)     # MLX stores OHWI


class Norm(nn.Module):
    def __init__(s, name):
        super().__init__(); s.register_buffer("w", W[name + ".weight"].view(1, -1, 1, 1)); s.register_buffer("b", W[name + ".bias"].view(1, -1, 1, 1))

    def forward(s, x):
        x = x - x.mean(1, keepdim=True); x = x / (x.abs().amax(1, keepdim=True) + 1e-3)
        return x * torch.rsqrt((x * x).mean(1, keepdim=True)) * s.w + s.b


class Layer(nn.Module):
    def __init__(s, i):
        super().__init__(); p = f"layers.{i}."; s.n1, s.n2 = Norm(p + "self_attn_layer_norm"), Norm(p + "final_layer_norm")
        s.q, s.k, s.v, s.o = (lin(p + "self_attn." + n) for n in ("q_proj", "k_proj", "v_proj", "out_proj")); s.fc1, s.fc2 = lin(p + "fc1"), lin(p + "fc2")

    def forward(s, x, km):
        h = s.n1(x); q, k, v = (f(h).reshape(H, HD, T).permute(0, 2, 1) for f in (s.q, s.k, s.v))
        a = torch.softmax((q * HD ** -0.5) @ k.transpose(1, 2) + km.reshape(1, 1, T), -1) @ v
        x = x + s.o(a.permute(0, 2, 1).reshape(1, D, 1, T))
        return x + s.fc2(gelu(s.fc1(s.n2(x))))


class Encoder(nn.Module):
    def __init__(s):
        super().__init__(); s.convs = nn.ModuleList(down(f"conv2d{i}") for i in (1, 2, 3)); s.conv_out = lin("conv_out")
        s.layers = nn.ModuleList(Layer(i) for i in range(L)); s.ln_post = Norm("ln_post"); s.p1, s.p2 = lin("proj1"), lin("proj2")
        t = torch.arange(TOK).float()[:, None] * torch.exp(-math.log(10000.0) / (D // 2 - 1) * torch.arange(D // 2).float())[None]
        s.register_buffer("pos", torch.cat([t.sin(), t.cos()], 1).T.repeat(1, NCH).view(1, D, 1, T))     # restarts every block

    def forward(s, mel, km):
        x = mel.reshape(128, NCH, 100).permute(1, 0, 2).unsqueeze(1)                                      # [8, 1, 128, 100]
        for c in s.convs: x = gelu(c(x))                                                                  # [8, C, 16, 13]
        x = s.conv_out(x.reshape(NCH, -1, TOK).permute(1, 0, 2).reshape(1, -1, 1, T)) + s.pos
        for l in s.layers: x = l(x, km)
        return s.p2(gelu(s.p1(s.ln_post(x)))).reshape(1, -1, T).transpose(1, 2)


torch.set_grad_enabled(False)
import coreai_torch
from coreai_opt.casting import cast_to_16_bit_precision
mel = torch.from_numpy(np.load(sys.argv[3])).float().reshape(1, 128, 800) if len(sys.argv) > 3 else torch.randn(1, 128, 800) * 0.5
km = torch.zeros(1, 1, 1, T); m = Encoder().eval()
EXACT = True; ref = m(mel, km).numpy(); EXACT = False
QUANT = os.environ.get("QUANT"); n_quant = 0
if QUANT:
    Z = np.load(QUANT); PART = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.out_proj",
                                "fc1": "fc1", "fc2": "fc2"}
    def target(n):       # name in the npz -> name in the checkpoint
        n = n.removesuffix("_weight")
        if re.fullmatch(r"c\d", n): return f"conv2d{n[1:]}.weight"
        if re.fullmatch(r"p\d", n): return f"proj{n[1:]}.weight"
        if n == "conv_out": return "conv_out.weight"
        l, k = re.fullmatch(r"layers_(\d+)_(\w+)", n).groups(); return f"layers.{l}.{PART[k]}.weight"
    for n in Z.files:
        if n.endswith("|bits"): continue
        t = target(n); w = torch.from_numpy(Z[n]).float()
        if t.startswith("conv2d"): w = w.permute(0, 2, 3, 1).contiguous()
        assert w.shape == W[t].shape, (t, w.shape, W[t].shape); W[t] = w; n_quant += 1
    m = Encoder().eval()
t0 = time.time(); ex = (mel.half(), km.half())
ep = torch.export.export(m.half(), ex, strict=False).run_decompositions(coreai_torch.get_decomp_table()); cast_to_16_bit_precision(ep)
cv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
cv.add_exported_program(ep, input_names=["mel", "km"], output_names=["emb"], entrypoint_name="main")
prog = cv.to_coreai()
if QUANT:                # every group of G rows already holds at most 2^bits values: store them without changing any
    from coreai_opt.coreai_utils.common import CompressionGranularity as CG
    from coreai_opt.coreai_utils.passes import weight_palettization as wp
    compress, should, stored = wp._blockwise_compress, wp._should_compress_op, 0
    for bits, G in ((4, 8), (6, 8), (8, 16)):
        def pick(op, *a, **k):
            if not should(op, *a, **k): return False
            w = wp._get_constant_value_as_np_array(op)
            return len(w) % G == 0 and all(len(np.unique(w[r:r + G])) <= 1 << bits for r in range(0, len(w), G))
        def exact(data, mode, *a, **k):
            global stored
            r = compress(data, "UNIQUE", *a, **k); g = len(data) // G; lut = np.asarray(r.lut).reshape(g, -1)
            i = np.asarray(r.indices).reshape(g, -1).astype(np.int64)
            assert np.array_equal(np.take_along_axis(lut, i, 1).reshape(data.shape), data), "values changed"; stored += 1; return r
        wp._should_compress_op, wp._blockwise_compress = pick, exact
        # enable_fast_kmeans_mode (default True) rounds the weights to 4 decimals first
        prog = wp.palettize_weights(prog, lut_dtype=None, n_bits=bits, granularity=CG.PER_GROUPED_CHANNEL, group_size=G,
                                    weight_num_threshold=100000, enable_fast_kmeans_mode=False)
    wp._should_compress_op, wp._blockwise_compress = should, compress; assert stored == n_quant, (stored, n_quant)
prog.optimize(); shutil.rmtree(out, ignore_errors=True); out.parent.mkdir(parents=True, exist_ok=True); prog.save_asset(out)
mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
print(json.dumps({"saved": str(out), "mb": round(mb), "convert_s": round(time.time() - t0, 1)}), flush=True)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr_ane import Encoder as AneEncoder
t0 = time.time(); enc = AneEncoder(str(out)); load = time.time() - t0; x, k = ex[0].numpy(), ex[1].numpy()
y = enc.run(x, k).astype(np.float32); ts = []
for _ in range(35):
    t = time.perf_counter(); enc.run(x, k); ts.append((time.perf_counter() - t) * 1000)
print(json.dumps({"first_load_s": round(load, 1), "p50_ms": round(float(np.median(ts[5:])), 2),
                  "rel_err_vs_fp32": round(float(np.linalg.norm(y - ref) / np.linalg.norm(ref)), 4)}), flush=True)
