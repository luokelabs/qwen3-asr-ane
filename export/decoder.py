"""Qwen3-ASR-1.7B text decoder -> Core AI (.aimodel) for the ANE, host-owned KV.

    export/decoder.py <source model dir> <out dir>

Each entry point reads the KV history (inputs k<i>/v<i>, (NKV, CAP, HD)) and returns only the rows of this call
(kn<i>/vn<i>, (NKV, T, HD)); the host writes them into the history buffers (asr_ane.Decoder.step). Layout (1, D, 1, T),
1x1 convolutions, RMSNorm divided by max|x| first so x*x stays inside fp16 (Qwen3's massive activations reach ~10^4).
Packages: chunk<c>.aimodel (layers c*LPC..; entries v1/v8/p64 = T rows per call, sharing weights) and head.aimodel
(final norm + tied embedding head in HP=4 row parts, entries v1, v64). Also writes embed.f16 (raw fp16 table) and build.json.

env (the build in use, k8mx: scripts/build.sh):
  CAP=512       KV history rows                NCHUNK=4     chunks (4 x 7 layers; a ~1.1 GB program fails to load on the ANE)
  TS=64         decoder entries (rows/call)    HEAD_TS=1,64 head entries
  DS=128        down_proj input /DS, output *DS: int8 weights on the ANE overflow fp16 on Qwen3's large activations
  QUANT=lut4    lut4 (with QX) | int8c (per-channel int8) | none (fp16)
  QX=<file>     quant/quant4.py output: exact 4-bit LUT weights (16 values per group of QG rows)
  QG=8          rows per LUT group in QX       KEEP8=<regex> matrices kept at per-channel int8, e.g. 'L[0-9]+\\.(dn|k)'
  ONLY=0|1|..|head   build one package (to keep peak memory low)
"""
import re, sys, os, json, time, shutil, gc
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file

md, out = sys.argv[1], sys.argv[2]
CAP, NCHUNK, QUANT, ONLY = int(os.environ.get("CAP", 512)), int(os.environ.get("NCHUNK", 4)), os.environ.get("QUANT", "int8c"), os.environ.get("ONLY", "")
DS = float(os.environ.get("DS", 128))
HEAD_TS = [int(t) for t in os.environ.get("HEAD_TS", "1,64").split(",")]
TS = [int(t) for t in os.environ.get("TS", "64").split(",")]
os.makedirs(out, exist_ok=True)
cfg = json.load(open(f"{md}/config.json"))["thinker_config"]["text_config"]
D, NH, NKV, HD, NL, EPS = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["num_hidden_layers"], cfg["rms_norm_eps"]
LPC, GRP, HP = NL // NCHUNK, NH // NKV, 4
SD = {}
for f in sorted(os.listdir(md)):
    if f.endswith(".safetensors"): SD.update({k: v for k, v in load_file(f"{md}/{f}").items() if not k.startswith("audio_tower")})


def deq(p):   # MLX affine 8-bit (mlx-community/Qwen3-ASR-1.7B-8bit)
    w = SD[p + ".weight"].numpy().view(np.uint8).astype(np.float32); s = SD[p + ".scales"].float().numpy(); b = SD[p + ".biases"].float().numpy()
    o, i = w.shape; g = i // s.shape[1]
    return torch.from_numpy((w.reshape(o, -1, g) * s[..., None] + b[..., None]).reshape(o, i)).half()


def vec(p): return SD[p].half()


QX = os.environ.get("QX"); QW = load_file(QX) if QX else None
KEEP8 = re.compile(os.environ["KEEP8"]) if os.environ.get("KEEP8") else None


def conv(w):
    c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False); c.weight = nn.Parameter(w.reshape(*w.shape, 1, 1), requires_grad=False); return c


class QConv(nn.Module):
    """A quant4.py matrix: LUT values gathered into an fp16 weight that holds <= 16 distinct values per LUT group, so the
    palettizer (UNIQUE mode) stores it exactly; the per-channel scale is a multiply after the conv."""
    def __init__(s, name):
        super().__init__(); lut, idx, sc = QW[name + ".lut"].float(), QW[name + ".idx"].long(), QW[name + ".s"].float(); c = sc.median()
        if lut.dim() == 2: G = lut.shape[0]; w = torch.gather(lut.half(), 1, idx.reshape(G, -1)).reshape(idx.shape)   # per-group LUTs (rows)
        else: w = (lut * c).half()[idx]
        s.c = conv(w); s.register_buffer("s", (sc / c).half().reshape(1, -1, 1, 1))

    def forward(s, x): return s.c(x) * s.s


def lin(name, p): return QConv(name) if QW is not None and not (KEEP8 and KEEP8.fullmatch(name)) else conv(deq(p))


def rms_hidden(x, w):     # over channels (dim 1); divide by max first so x*x stays in fp16 range
    # amax + 1e-3, not amax.clamp_min(1e-3): with the clamp the offline ANE compile (xcrun coreai-build) yields no ANE program
    m = x.abs().amax(1, keepdim=True) + 1e-3; xs = x / m
    return xs * torch.rsqrt((xs * xs).mean(1, keepdim=True) + EPS / (m * m)) * w


def rms_last(x, w):
    m = x.abs().amax(-1, keepdim=True) + 1e-3; xs = x / m
    return xs * torch.rsqrt((xs * xs).mean(-1, keepdim=True) + EPS / (m * m)) * w


class Layer(nn.Module):
    def __init__(s, i):
        super().__init__(); p = f"model.layers.{i}."
        s.q, s.k, s.v, s.o = (lin(f"L{i}.{a}", p + "self_attn." + n) for a, n in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("o", "o_proj")))
        s.g, s.u, s.dn = (lin(f"L{i}.{a}", p + "mlp." + n) for a, n in (("g", "gate_proj"), ("u", "up_proj"), ("dn", "down_proj")))
        s.register_buffer("ln1", vec(p + "input_layernorm.weight").reshape(1, -1, 1, 1)); s.register_buffer("ln2", vec(p + "post_attention_layernorm.weight").reshape(1, -1, 1, 1))
        s.register_buffer("qn", vec(p + "self_attn.q_norm.weight")); s.register_buffer("kn", vec(p + "self_attn.k_norm.weight"))

    def forward(s, x, cos, sin, mask, k_st, v_st):
        T = x.shape[-1]; h = rms_hidden(x, s.ln1)
        tm = lambda t, n: t.reshape(n * HD, T).transpose(0, 1).reshape(T, n, HD)
        q = rms_last(tm(s.q(h), NH), s.qn); k = rms_last(tm(s.k(h), NKV), s.kn); v = tm(s.v(h), NKV)
        c3, s3 = cos.reshape(T, 1, HD), sin.reshape(T, 1, HD)
        rope = lambda t: t * c3 + torch.cat([-t[..., HD // 2:], t[..., :HD // 2]], -1) * s3
        q, kt, vt = rope(q), rope(k).permute(1, 0, 2), v.permute(1, 0, 2)          # kt, vt (NKV, T, HD)
        q4 = q.reshape(T, NKV, GRP, HD).permute(1, 2, 0, 3).reshape(NKV, GRP * T, HD) * HD ** -0.5
        sc_h = (q4 @ k_st.transpose(1, 2)).reshape(NKV, GRP, T, CAP)               # against the history
        sc_b = (q4 @ kt.transpose(1, 2)).reshape(NKV, GRP, T, T)                   # against this call's rows
        pr = torch.softmax(torch.cat([sc_h, sc_b], -1) + mask.reshape(1, 1, T, CAP + T), -1).reshape(NKV, GRP * T, CAP + T)
        o = pr[:, :, :CAP] @ v_st + pr[:, :, CAP:] @ vt
        o = o.reshape(NKV, GRP, T, HD).permute(2, 0, 1, 3).reshape(T, NH * HD).transpose(0, 1).reshape(1, NH * HD, 1, T)
        x = x + s.o(o); h = rms_hidden(x, s.ln2)
        return x + s.dn(F.silu(s.g(h)) * s.u(h) * (1.0 / DS)) * DS, kt, vt


class Entry(nn.Module):
    def __init__(s, layers, T): super().__init__(); s.layers, s.T = layers, T
    def input_names(s): return ["x", "cos", "sin", "mask"] + [f"{a}{j}" for j in range(len(s.layers)) for a in "kv"]
    def output_names(s): return ["y"] + [f"{a}n{j}" for j in range(len(s.layers)) for a in "kv"]

    def example(s):
        T, f = s.T, torch.float16
        return (torch.randn(1, D, 1, T, dtype=f) * 0.1, torch.ones(T, HD, dtype=f), torch.zeros(T, HD, dtype=f), torch.zeros(T, CAP + T, dtype=f),
                *[torch.zeros(NKV, CAP, HD, dtype=f) for _ in range(2 * len(s.layers))])

    def forward(s, x, cos, sin, mask, *kv):
        outs = []
        for j, L in enumerate(s.layers):
            x, kt, vt = L(x, cos, sin, mask, kv[2 * j], kv[2 * j + 1]); outs += [kt, vt]
        return (x, *outs)


class HeadW(nn.Module):
    def __init__(s):
        super().__init__(); s.register_buffer("nw", vec("model.norm.weight").reshape(1, -1, 1, 1))
        s.parts = nn.ModuleList(QConv(f"head.{j}") for j in range(HP)) if QW is not None else nn.ModuleList(conv(w.contiguous()) for w in deq("model.embed_tokens").chunk(HP, 0))


class Head(nn.Module):
    def __init__(s, W, T): super().__init__(); s.T, s.W = T, W
    def input_names(s): return ["x"]
    def output_names(s): return [f"l{i}" for i in range(HP)]
    def example(s): return (torch.randn(1, D, 1, s.T, dtype=torch.float16),)
    def forward(s, x): h = rms_hidden(x, s.W.nw); return tuple(p(h) for p in s.W.parts)


def quantize(prog):
    from coreai_opt.coreai_utils.common import CompressionGranularity as CG, DType
    from coreai_opt.coreai_utils.passes.weight_quantization import quantize_weights
    if QUANT == "int8c":
        return quantize_weights(prog, dtype=DType.INT8, granularity=CG.PER_CHANNEL, weight_num_threshold=100000)
    if QUANT == "lut4":   # the weights already hold <= 16 values per group: keep them exactly (as Forge's coreai_chunk_port does)
        from coreai_opt.coreai_utils.passes import weight_palettization as wp
        orig = wp._blockwise_compress
        wp._blockwise_compress = lambda data, mode, *a, **k: orig(data, "UNIQUE", *a, **k)
        G = int(os.environ.get("QG", 0)); g = dict(granularity=CG.PER_GROUPED_CHANNEL, group_size=G) if G else dict(granularity=CG.PER_TENSOR)
        if KEEP8:   # mixed: palettize only the tensors that hold <= 16 values per group, int8 the rest (the KEEP8 matrices) afterwards
            sc = wp._should_compress_op
            def only_lut(op, *a, **k):
                if not sc(op, *a, **k): return False
                w = wp._get_constant_value_as_np_array(op); return len(np.unique(w[:G] if G else w)) <= 16
            wp._should_compress_op = only_lut
            prog = wp.palettize_weights(prog, lut_dtype=None, n_bits=4, weight_num_threshold=100000, **g); wp._should_compress_op = sc
            return quantize_weights(prog, dtype=DType.INT8, granularity=CG.PER_CHANNEL, weight_num_threshold=100000)
        return wp.palettize_weights(prog, lut_dtype=None, n_bits=4, weight_num_threshold=100000, **g)
    return prog


def save(mods, path):
    import coreai_torch
    from coreai_opt.casting import cast_to_16_bit_precision
    cv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    for name, m in mods:
        ep = torch.export.export(m, m.example(), strict=False).run_decompositions(coreai_torch.get_decomp_table())
        cast_to_16_bit_precision(ep)
        cv.add_exported_program(ep, input_names=m.input_names(), output_names=m.output_names(), entrypoint_name=name)
    prog = quantize(cv.to_coreai()); prog.optimize()
    shutil.rmtree(path, ignore_errors=True); prog.save_asset(Path(path))
    mb = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(path) for f in fs) / 1e6
    print(json.dumps({"saved": os.path.basename(path), "mb": round(mb), "secs": round(time.time() - t0)}), flush=True)


t0 = time.time()
with torch.no_grad():
    for c in range(NCHUNK):
        if ONLY and ONLY != str(c): continue
        layers = nn.ModuleList(Layer(i) for i in range(c * LPC, (c + 1) * LPC)).eval()
        save([(f"{'v' if T <= 8 else 'p'}{T}", Entry(layers, T).eval()) for T in TS], f"{out}/chunk{c}.aimodel"); del layers; gc.collect()
    if not ONLY or ONLY == "head":
        hw = HeadW().eval(); save([(f"v{T}", Head(hw, T).eval()) for T in HEAD_TS], f"{out}/head.aimodel")
        deq("model.embed_tokens").numpy().astype(np.float16).tofile(f"{out}/embed.f16")
json.dump({"CAP": CAP, "NCHUNK": NCHUNK, "QUANT": QUANT, "DS": DS, "TS": TS, "HEAD_TS": HEAD_TS, "HP": HP,
           "QX": os.path.basename(QX) if QX else None, "KEEP8": os.environ.get("KEEP8")}, open(f"{out}/build.json", "w"))
