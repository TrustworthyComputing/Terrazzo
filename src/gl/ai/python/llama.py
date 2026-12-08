#!/usr/bin/env python3
"""The Llama-3-8B model data bench_llama reads: `llama.py [fetch] [calibrate]`, by default both.

The FP16 model: BF16 weights rounded to FP16, FP16 products, FP32 norms and softmax. An input is the public [BOS]
prefix and 128 private tokens. Intervals are the min m and max M over WikiText-2 train windows, widened by 1.2."""

import hashlib
import json
import math
import struct
import sys
import urllib.request
from functools import cache
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_url
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from remez import even_error, minimax, smallest_degree

DATA = Path(__file__).resolve().parents[1] / "llama3-8b/data/meta-llama-3-8b"
WIKITEXT = "b08601e04326c79dfdd32d625aee71d232d685c3"  # Salesforce/wikitext
P, F, HEADS, KV, DH, LAYERS, INPUTS = 128, 4096, 32, 8, 128, 32, 16
BOS, EOS, EPS = 128000, 128001, 1e-5
ROUNDS, ROOT_DEGREE, ROOT_TOLERANCE = range(2, 7), 127, 1.2 ** 0.25 - 1
RMSNORM_DEGREES, SILU_DEGREES, FINAL_DEGREES = (31, 63, 127, 255), (31, 47, 63, 95, 127, 191, 255), (127, 255, 511)
RMSNORM_TOLERANCE, SILU_TOLERANCE = 4e-6, 5e-7
BLOCKS, REFRESH_BOUND = 16, 511.0  # a level-0 slice refresh takes bounds up to 511.998 at 2^38


def fetch():
    """Config, tokenizer and weights from an ungated mirror, each file downloaded whole and its bytes checked against
    the release's SHA-256 (git's blob hash for the JSON files); at most two weight shards are on disk at a time."""
    mirror = "NousResearch/Meta-Llama-3-8B"
    release = {s.rfilename: s.lfs.sha256 if s.lfs else s.blob_id for s in
               HfApi(token=False).model_info("meta-llama/Meta-Llama-3-8B", files_metadata=True).siblings}

    def download(name):  # hashed as it arrives; kept only if it matches
        part, digest = DATA / f"{name}.part", hashlib.sha256()
        with urllib.request.urlopen(hf_hub_url(mirror, name), timeout=600) as response, open(part, "wb") as f:
            while chunk := response.read(1 << 24):
                digest.update(chunk)
                f.write(chunk)
        if not name.endswith(".safetensors"):
            digest = hashlib.sha1(b"blob %d\0" % part.stat().st_size + part.read_bytes())
        if digest.hexdigest() != release.get(name):
            part.unlink()
            sys.exit(f"{mirror}/{name}: the downloaded bytes differ from the release")
        part.rename(DATA / name)

    DATA.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "model.safetensors.index.json"):
        download(name)
    index = json.loads((DATA / "model.safetensors.index.json").read_text())["weight_map"]
    files = {"embed_tokens": ("model.embed_tokens.",), **{f"layer{l}": (f"model.layers.{l}.",) for l in range(LAYERS)},
             "head": ("model.norm.", "lm_head.")}
    shards = {file: {index[k] for k in index if k.startswith(prefixes)} for file, prefixes in files.items()}
    todo = [file for file in files if not (DATA / f"{file}.safetensors").exists()]
    for i, file in enumerate(todo):
        tensors = {}
        for shard in sorted(shards[file]):
            if not (DATA / shard).exists():
                download(shard)
            with safe_open(DATA / shard, "pt") as f:
                tensors |= {k: f.get_tensor(k) for k in f.keys() if k.startswith(files[file])}
        assert all(t.dtype == torch.bfloat16 for t in tensors.values()), file
        save_file(tensors, str(DATA / f"{file}.safetensors"))
        print(f"wrote {file}", flush=True)
        for shard in shards[file] - set().union(*(shards[f] for f in todo[i + 1:])):
            (DATA / shard).unlink()


@cache
def stream(split):
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split, revision=WIKITEXT)["text"])
    return np.array(AutoTokenizer.from_pretrained(str(DATA)).encode(text, add_special_tokens=False), dtype=np.int64)


def windows(split, n):
    """Every non-overlapping n-token window of the split's token stream, behind [BOS]."""
    s = stream(split)
    w = s[: len(s) // n * n].reshape(-1, n)
    return np.concatenate([np.full((len(w), 1), BOS, dtype=np.int64), w], axis=1)


def truncated(w, count, keep, rng):
    """Random windows whose tokens past keep + [1, P) private ones are <|end_of_text|>."""
    out = w[rng.choice(len(w), size=count, replace=False)].copy()
    for row, length in zip(out, rng.integers(1, P, size=count)):
        row[1 + keep + length :] = EOS
    return out


def test_batch():
    """The 16 WikiText-2 test windows evenly spaced through the split, and their indices."""
    test = windows("test", P)
    starts = np.linspace(0, len(test) - 1, INPUTS).round().astype(np.int64)
    return test[starts], starts


def rms(x):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS)


@cache
def hadamard(n):
    """H / sqrt(n) in FP16 (exact): x Q = (x * signs) H / sqrt(n)."""
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return (h / math.sqrt(n)).half().cuda()


def rotate(x, signs):
    return ((x * signs).half() @ hadamard(x.shape[-1])).float()


class Rope:
    def __init__(self, t):
        inverse = 1.0 / (500000.0 ** (torch.arange(0, DH, 2, dtype=torch.float64) / DH))
        emb = (torch.arange(t, dtype=torch.float64)[:, None] * inverse).repeat(1, 2)
        self.cos, self.sin = emb.cos().float().cuda(), emb.sin().float().cuda()
        self.causal = torch.tril(torch.ones(t, t, dtype=torch.bool, device="cuda"))

    def __call__(self, x):  # [B, H, T, DH]
        return x * self.cos + torch.cat((-x[..., DH // 2 :], x[..., : DH // 2]), dim=-1) * self.sin


def load_layer(l):
    prefix = f"model.layers.{l}."
    return {k.removeprefix(prefix): v.half().cuda() for k, v in load_file(str(DATA / f"layer{l}.safetensors")).items()}


def forward(w, h0, rope, keep=None):
    B, T = h0.shape[:2]
    lin = lambda x, name: (x.half() @ w[name + ".weight"].T).float()
    x1 = rms(h0) * w["input_layernorm.weight"].float()
    q = rope(lin(x1, "self_attn.q_proj").view(B, T, HEADS, DH).transpose(1, 2))
    k = rope(lin(x1, "self_attn.k_proj").view(B, T, KV, DH).transpose(1, 2))
    scores = (q @ k.repeat_interleave(HEADS // KV, 1).transpose(-1, -2)) / math.sqrt(DH)
    v = lin(x1, "self_attn.v_proj").view(B, T, KV, DH).transpose(1, 2).repeat_interleave(HEADS // KV, 1)
    attention = torch.softmax(scores.masked_fill(~rope.causal, float("-inf")), dim=-1)
    ctx = (attention @ v).transpose(1, 2).reshape(B, T, F)
    h1 = h0 + lin(ctx, "self_attn.o_proj")
    x2 = rms(h1) * w["post_attention_layernorm.weight"].float()
    gate = lin(x2, "mlp.gate_proj")
    h2 = h1 + lin(torch.nn.functional.silu(gate) * lin(x2, "mlp.up_proj"), "mlp.down_proj")
    if keep is not None:
        keep.update(h0=h0, h1=h1, ctx=ctx, scores=scores, gate=gate)
    return ctx, h1, h2


def measure(st, rows, causal, s1, s2):
    h0, h1 = st["h0"][:, rows], st["h1"][:, rows]
    out = {"ms1": (h0 * h0).mean(-1), "ms2": (h1 * h1).mean(-1), "gate": st["gate"][:, rows],
           "x1n_rot": rotate(rms(h0), s1).abs(), "x2n_rot": rotate(rms(h1), s1).abs(),
           "ctx_rot": rotate(st["ctx"][:, rows].reshape(*h0.shape[:-1], -1, DH), s2).abs()}
    for name, h in (("blk1_rot", h0), ("blk2_rot", h1)):
        v = rotate(h, s1)
        out[name] = (v * v).reshape(*v.shape[:-1], BLOCKS, F // BLOCKS).sum(-1).amax(-1)
    sc, c = st["scores"][:, :, rows], causal[rows]
    d = sc - sc[..., :1]  # the public sink key subtracted from every key
    out["shifted"] = (d[..., 1:], c[:, 1:].expand_as(d[..., 1:]))
    for rounds in ROUNDS:
        y = torch.exp(d / 2**rounds).masked_fill(~c, 0.0)
        y[..., 0] = 1.0
        for k in range(rounds):
            s = (y * y).sum(-1)
            out[f"norm{k}/{rounds}"] = s
            y = y * y / s[..., None]  # (y r(s))^2 with r = s^(-1/2)
    return out


def fold(seen, measured):
    for k, v in measured.items():
        v, mask = v if isinstance(v, tuple) else (v, None)
        lo, hi = (v.min(), v.max()) if mask is None else (torch.where(mask, v, math.inf).min(),
                                                          torch.where(mask, v, -math.inf).max())
        seen[k] = (lo, hi) if k not in seen else (torch.minimum(seen[k][0], lo), torch.maximum(seen[k][1], hi))


def extremes(weights, embed, sources, rows, batch, s1, s2):
    rope, seen = Rope(sources[0].shape[1]), [{} for _ in range(len(weights) + 1)]
    for source in sources:
        for b in range(0, len(source), batch):
            h = embed[torch.as_tensor(source[b : b + batch], device="cuda")].float()
            for w, layer in zip(weights, seen):
                st = {}
                h = forward(w, h, rope, st)[2]
                fold(layer, measure(st, rows, rope.causal, s1, s2))
            fold(seen[-1], {"ms": (h[:, 1:] * h[:, 1:]).mean(-1), "h_rot": rotate(h[:, 1:], s1).abs()})
    return [{k: [float(lo), float(hi)] for k, (lo, hi) in layer.items()} for layer in seen]


def rmsnorm_error(lo, hi, newton=True):
    m = np.geomspace(lo, hi, 20001)

    def error(d):
        y = minimax(lambda t: 1 / np.sqrt(t + EPS), lo, hi, d + 1, relative=True)(m)
        if newton:
            y = y * (1.5 - 0.5 * (m + EPS) * y * y)
        return float(np.abs(y * np.sqrt(m + EPS) - 1).max())
    return error


def root_error(lo, hi):
    if lo <= 0:
        return math.inf
    m = np.geomspace(lo, hi, 20001)
    return float(np.abs(minimax(lambda t: 1 / np.sqrt(t), lo, hi, ROOT_DEGREE + 1, relative=True)(m) * np.sqrt(m) - 1).max())


def softmax_rounds(r, top):
    """The fewest rounds whose inverse roots fit their row sums widened to [m / 1.2, top M], and those intervals."""
    widened = lambda key: [r[key][0] / 1.2, top * r[key][1]]
    rounds = next((n for n in ROUNDS if all(root_error(*widened(f"norm{k}/{n}")) <= ROOT_TOLERANCE for k in range(n))),
                  ROUNDS[-1])
    return rounds, {f"norm{k}": widened(f"norm{k}/{rounds}") for k in range(rounds)}


@torch.inference_mode()
def calibrate():
    """calibration.json and each layer's test batch llama_test_layer{L}_wikitext2_16_fp32.bin."""
    rng = np.random.Generator(np.random.PCG64(0))
    s1, s2 = (torch.as_tensor(rng.choice([-1.0, 1.0], size=n), device="cuda", dtype=torch.float32) for n in (F, DH))
    train = windows("train", P)
    prompt = [train[np.sort(rng.choice(len(train), 2048, replace=False))], truncated(train, 512, 0, rng)]
    rng = np.random.Generator(np.random.PCG64(3))
    train = windows("train", 2 * P)
    generated = [train[np.sort(rng.choice(len(train), 2048, replace=False))], truncated(train, 1024, P, rng)]
    embed = load_file(str(DATA / "embed_tokens.safetensors"))["model.embed_tokens.weight"].half().cuda()
    weights = [load_layer(l) for l in range(LAYERS)]

    test, starts = test_batch()
    h0, rope = embed[torch.as_tensor(test, device="cuda")].float(), Rope(P + 1)
    for l, w in enumerate(weights):
        ctx, h1, h2 = forward(w, h0, rope)
        # Layer l's input is layer l - 1's output, so only layer 0 stores it (version 2; the others version 3).
        with open(DATA / f"llama_test_layer{l}_wikitext2_{INPUTS}_fp32.bin", "wb") as f:
            f.write(b"LLMBAT2\0" + struct.pack("<8I", 3 if l else 2, l, INPUTS, P, F, 1, 0, 0))
            f.write(starts.astype("<u4").tobytes() + test[:, 1:].astype("<u4").tobytes())
            f.write(h0[0, :1].cpu().numpy().tobytes())
            for v in (ctx, h1, h2) if l else (h0, ctx, h1, h2):
                f.write(v[:, 1:].cpu().numpy().tobytes())
        h0 = h2

    *seen, final = extremes(weights, embed, prompt, slice(1, P + 1), 96, s1, s2)
    layers = []
    for l, r in enumerate(seen):
        rounds, norms = softmax_rounds(r, 1.2)
        sym = lambda k: [-1.2 * r[k][1], 1.2 * r[k][1]]
        gate = 1.2 * max(-r["gate"][0], r["gate"][1])
        iv = {"ms1": [0.3 * r["ms1"][0], 3.0 * r["ms1"][1]], "ms2": [0.3 * r["ms2"][0], 3.0 * r["ms2"][1]],
              "x1n_rot": sym("x1n_rot"), "x2n_rot": sym("x2n_rot"), "gate": [-gate, gate],
              "shifted": [1.6 * r["shifted"][0], 1.6 * r["shifted"][1]], **norms,
              **{k: [0.0, min(3.0 * r[k][1], REFRESH_BOUND / 1.125)] for k in ("blk1_rot", "blk2_rot")}}
        rmsnorm = max(smallest_degree(rmsnorm_error(*iv[k]), RMSNORM_DEGREES, RMSNORM_TOLERANCE) for k in ("ms1", "ms2"))
        silu = smallest_degree(even_error(lambda t: 0.5 * t * np.tanh(0.5 * t), gate), SILU_DEGREES, SILU_TOLERANCE)
        layers.append({"layer": l, "intervals": iv, "fill": iv["shifted"][0] + 0.5,  # masked keys inside exp's domain
                       "degrees": {"rmsnorm": rmsnorm, "exp": 23, "roots": [ROOT_DEGREE] * rounds, "silu": silu}})
    iv = {"ms": [0.3 * final["ms"][0], 3.0 * final["ms"][1]], "h_rot": [-1.2 * final["h_rot"][1], 1.2 * final["h_rot"][1]]}
    final = {"intervals": iv, "degrees": {
        "rmsnorm": smallest_degree(rmsnorm_error(*iv["ms"], newton=False), FINAL_DEGREES, RMSNORM_TOLERANCE)}}

    for layer, r in zip(layers, extremes(weights, embed, generated, slice(P + 1, 2 * P + 1), 32, s1, s2)):
        rounds, norms = softmax_rounds(r, 20.0)
        prompt_scores = layer["intervals"]["shifted"]  # the generation's exponential also holds the prompt's scores
        layer["decode"] = {"root_degrees": [ROOT_DEGREE] * rounds, "intervals": {
            "shifted": [min(prompt_scores[0], 1.6 * r["shifted"][0]), max(prompt_scores[1], 1.6 * r["shifted"][1])],
            "ctx_rot": [-1.6 * r["ctx_rot"][1], 1.6 * r["ctx_rot"][1]], **norms}}
    print("degrees (RMSNorm/SiLU/rounds/generated rounds)", *(
        f"{e['degrees']['rmsnorm']}/{e['degrees']['silu']}/{len(e['degrees']['roots'])}/"
        f"{len(e['decode']['root_degrees'])}" for e in layers), "final", final["degrees"]["rmsnorm"])
    (DATA / "calibration.json").write_text(json.dumps({"signs_r1": s1.int().tolist(), "signs_r2": s2.int().tolist(),
                                                       "layers": layers, "final_norm": final}, indent=1))


if __name__ == "__main__":
    for step in sys.argv[1:] or ["fetch", "calibrate"]:
        {"fetch": fetch, "calibrate": calibrate}[step]()
