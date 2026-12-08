#!/usr/bin/env python3
"""The BERT model data bench_bert reads: `bert.py base|large [train] [calibrate] [fixture]`, by default all three.
train fine-tunes on SST-2, calibrate writes calibration.json, fixture the 256-sentence test batch (base: also the
whole test split as 8 batches)."""

import argparse
import json
import math
import os
import shutil
import struct
import time
from pathlib import Path

# One GPU, the first visible: with several, the Trainer would split each step across all of them, which changes the
# effective batch and so the fine-tuned model. Set before torch loads CUDA.
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments, set_seed

from remez import even_error, smallest_degree

AI = Path(__file__).resolve().parents[1]
CACHE = AI / "bert/data/huggingface"
MODELS = {"base": ("bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594", AI / "bert/data"),
          "large": ("bert-large-uncased", "6da4b6a26a1877e173fca3225479512db81a5e5b", AI / "bert-large/data")}
GLUE = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"    # nyu-mll/glue: training and calibration
SETFIT = "00ea8ccb7a54b4e3780a3e51aa3f80361ff849c0"  # SetFit/sst2: the labelled test split
T, SEED, BATCH = 128, 42, 512
# Softmax: 3 rounds, exp(x / 8) on the 96-wide window below each layer's shift, degree-127 inverse roots on the norms
# widened by 10%; each head's gain puts its first norm's maximum at 0.5, under the certified [0, 2].
ROUNDS, WIDTH, NORM_MARGIN, FIRST_NORM_MAX = 3, 96.0, 0.10, 0.5
# GELU(x) = x/2 + f(x), f even: per layer the smallest degree fitting f within 1e-4 on [-r, r], r = 1.1 max |input|.
GELU_DEGREES = (31, 47, 63, 95, 127, 191, 255, 383, 511, 767, 1023)
gelu_even = lambda t: 0.5 * t * np.vectorize(math.erf)(t / math.sqrt(2.0))


def train(name, revision, out):
    set_seed(SEED)
    repo = "google-bert/" + name
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, cache_dir=CACHE)
    model = AutoModelForSequenceClassification.from_pretrained(repo, revision=revision, cache_dir=CACHE, num_labels=2)
    glue = load_dataset("nyu-mll/glue", "sst2", revision=GLUE, cache_dir=CACHE)
    glue = glue.map(lambda b: {**tokenizer(b["sentence"], padding="max_length", truncation=True, max_length=T),
                               "labels": b["label"]}, batched=True, remove_columns=glue["train"].column_names,
                    keep_in_memory=True)
    args = TrainingArguments(output_dir=str(out), learning_rate=2e-5, per_device_train_batch_size=32,
                             save_strategy="no", tf32=False, full_determinism=True)
    trainer = Trainer(model, args, train_dataset=glue["train"], eval_dataset=glue["validation"],
                      compute_metrics=lambda p: {"accuracy": float((p.predictions.argmax(-1) == p.label_ids).mean())})
    # Preheat the GPU; its two random matrices advance the CUDA generator the dropout masks draw from.
    a = torch.randn((4096, 4096), device="cuda")
    b, end = torch.randn_like(a), time.perf_counter() + 0.5
    while time.perf_counter() < end:
        a @ b
    torch.cuda.synchronize()
    trainer.train()
    print(trainer.evaluate())
    trainer.model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    # Every later step reads the fine-tuned model in out, so the downloaded checkpoint goes.
    shutil.rmtree(CACHE / f"models--google-bert--{name}", ignore_errors=True)


def scores(attention, h):
    q, k = (f(h).view(*h.shape[:-1], -1, attention.attention_head_size).transpose(1, 2)
            for f in (attention.query, attention.key))
    return torch.matmul(q, k.transpose(2, 3)) * attention.scaling


def clenshaw(x, c):
    b1 = b2 = torch.zeros_like(x)
    for a in c.flip(0)[:-1]:
        b1, b2 = a + 2 * x * b1 - b2, b1
    return c[0] + x * b1 - b2


def certify(low, high):
    """A round's inverse-root interval: the norms widened by NORM_MARGIN, its half-width a power of 4."""
    lo, hi = math.nextafter(low * (1.0 - NORM_MARGIN), 0.0), high * (1.0 + NORM_MARGIN)
    half = max(1.0, math.ldexp(1.0, 2 * math.ceil(0.5 * math.log2(0.5 * (hi - lo)))))
    while lo + 2.0 * half < hi:
        half *= 2.0
    return [lo, lo + 2.0 * half]


@torch.inference_mode()
def calibrate(out):
    tokenizer = AutoTokenizer.from_pretrained(out)
    model = AutoModelForSequenceClassification.from_pretrained(out, attn_implementation="eager").cuda().eval()
    sentences = list(load_dataset("nyu-mll/glue", "sst2", revision=GLUE, cache_dir=CACHE, split="train")["sentence"])
    encoded = tokenizer(sentences, padding="max_length", truncation=True, max_length=T, return_tensors="pt")
    layers, seen, keys = model.bert.encoder.layer, {}, []

    def extreme(name, v, keep=None, dim=()):
        lo = (v if keep is None else torch.where(keep, v, math.inf)).amin(dim)
        hi = (v if keep is None else torch.where(keep, v, -math.inf)).amax(dim)
        seen[name] = (lo, hi) if name not in seen else (torch.minimum(seen[name][0], lo), torch.maximum(seen[name][1], hi))

    def run(hooks):
        handles = [m.register_forward_pre_hook(lambda _, a, f=f: f(a[0], keys[0])) for m, f in hooks.items()]
        for b in range(0, len(sentences), BATCH):
            batch = {k: v[b : b + BATCH].cuda() for k, v in encoded.items()}
            keys[:] = [batch["attention_mask"].bool()[:, None, None, :]]
            model(**batch)
        for handle in handles:
            handle.remove()

    # Pass 1: LayerNorm's variance plus epsilon, GELU's input and the scores.
    hooks = {}
    for i, layer in enumerate(layers):
        for site, norm in (("attention", layer.attention.output.LayerNorm), ("output", layer.output.LayerNorm)):
            hooks[norm] = lambda x, _, name=f"{i}.{site}", eps=norm.eps: extreme(
                name, torch.var(x.reshape(-1, x.shape[-1]), dim=-1, correction=0) + eps)
        hooks[layer.intermediate.intermediate_act_fn] = lambda x, _, name=f"{i}.gelu": extreme(name, x)
        hooks[layer.attention.self] = lambda x, k, i=i: extreme(f"{i}.scores", scores(layers[i].attention.self, x), k)
    run(hooks)
    shift = [float(math.ceil(seen[f"{i}.scores"][1].item() + 1.0)) for i in range(len(layers))]

    # Pass 2: each round's norms per head at those shifts.
    bank = np.polynomial.Chebyshev.interpolate(np.exp, 31, domain=(-WIDTH / 2**ROUNDS, 0.0)).coef[:16]
    bank = torch.tensor(bank, dtype=torch.float32, device="cuda")

    def norms(i, x, keep):
        s = scores(layers[i].attention.self, x)
        extreme(f"{i}.shifted", s - shift[i], keep)
        v = clenshaw((torch.where(keep, s, shift[i] - WIDTH + 0.5) - (shift[i] - WIDTH / 2)) / (WIDTH / 2), bank)
        for r in range(ROUNDS):
            n = v.square().sum(dim=-1)
            extreme((i, r), n, dim=(0, 2))
            v = (v * torch.rsqrt(n)[..., None]).square()
    run({layer.attention.self: lambda x, k, i=i: norms(i, x, k) for i, layer in enumerate(layers)})

    get = lambda name: [t.tolist() for t in seen[name]]
    calibration = []
    for i in range(len(layers)):
        lo, hi = get(f"{i}.shifted")
        if lo < -WIDTH or hi > 0.0:
            raise RuntimeError(f"layer {i}'s scores less the shift [{lo}, {hi}] leave [-{WIDTH:g}, 0]")
        low, high = zip(*(get((i, r)) for r in range(ROUNDS)))
        # Softmax is invariant under a positive multiplier on one head's exponentials: folded into its coefficients.
        gains = [math.sqrt(FIRST_NORM_MAX / h) for h in high[0]]
        lows = [min(a * g ** 2 for a, g in zip(low[0], gains)), *map(min, low[1:])]
        highs = [max(a * g ** 2 for a, g in zip(high[0], gains)), *map(max, high[1:])]
        lo, hi = get(f"{i}.gelu")
        radius = 1.1 * max(-lo, hi)
        calibration.append({
            "layernorm": {"attention": get(f"{i}.attention"), "output": get(f"{i}.output"), "degree": 127},
            "gelu": {"radius": radius, "degree": smallest_degree(even_error(gelu_even, radius), GELU_DEGREES, 1e-4)},
            "softmax": {"shift": shift[i], "score_interval": [shift[i] - WIDTH, shift[i]], "rounds": ROUNDS,
                        "exponential_degree": 15, "exponential_fit_degree": 31, "inverse_root_degree": 127,
                        "head_exponential_gains": gains,
                        "norm_intervals": [{"certified": certify(a, b)} for a, b in zip(lows, highs)]}})
    print("GELU degrees", *(layer["gelu"]["degree"] for layer in calibration))
    (out / "calibration.json").write_text(json.dumps({
        "population": "all_token_rows", "hidden_size": model.config.hidden_size,
        "margins": {"layernorm": {"low": 0.8, "high": 1.15}}, "pooler": {"bound": 25.0, "degree": 127},
        "layers": calibration}, indent=1))


@torch.inference_mode()
def fixtures(out, parts, first=0):
    """Each batch's inputs and the model's reference values: for the 256-input batch the layer's checkpoints, its
    input and output, the logits and the pooler's values (version 2); for the test-split parts only the input and
    the logits (version 3), which is all their accuracy run reads."""
    test = load_dataset("SetFit/sst2", split="test", revision=SETFIT, cache_dir=CACHE)
    tokenizer = AutoTokenizer.from_pretrained(out)
    model = AutoModelForSequenceClassification.from_pretrained(out).cuda().eval()
    layers, width, layer = model.config.num_hidden_layers, model.config.hidden_size, model.bert.encoder.layer[first]
    got = {}
    keep_input = lambda name: lambda _, a: got.__setitem__(name, a[0])
    keep_output = lambda name: lambda _, a, o: got.__setitem__(name, o)
    layer.attention.output.LayerNorm.register_forward_pre_hook(keep_input("attention residual"))
    layer.attention.output.LayerNorm.register_forward_hook(keep_output("attention LayerNorm"))
    layer.output.dense.register_forward_hook(keep_output("FFN output"))
    layer.output.LayerNorm.register_forward_pre_hook(keep_input("FFN residual"))
    model.bert.pooler.dense.register_forward_hook(keep_output("pooler dense"))
    model.bert.pooler.activation.register_forward_hook(keep_output("pooler tanh"))
    gamma, beta = layer.attention.output.LayerNorm.weight, layer.attention.output.LayerNorm.bias
    rng = np.random.Generator(np.random.PCG64(SEED))
    # 256 random sentences, or part p's sentences 256p.. in order (padding repeats the last, labelled 2).
    batches = {"256_seed42": (rng.choice(len(test), size=256, replace=False), 256)}
    for p in range(8 if parts else 0):
        real = np.arange(256 * p, min(256 * (p + 1), len(test)))
        batches[f"part{p}"] = (np.r_[real, np.full(256 - len(real), real[-1])], len(real))
    for name, (selected, count) in batches.items():
        rows = test[selected.tolist()]
        labels = np.array(rows["label"])
        labels[count:] = 2
        encoded = tokenizer(rows["text"], padding="max_length", truncation=True, max_length=T, return_tensors="pt")
        part = name.startswith("part")
        values = []
        for b in range(0, 256, 64):
            output = model(**{k: v[b : b + 64].cuda() for k, v in encoded.items()}, output_hidden_states=True)
            h = output.hidden_states
            values.append([h[first], output.logits] if part else
                          [scores(layer.attention.self, h[first])[:, 0], got["attention residual"] / width,
                           (got["attention LayerNorm"] - beta) / gamma / 32.0, (got["FFN output"] + beta) / width,
                           got["FFN residual"] / width, h[first], h[first + 1], output.logits, got["pooler dense"],
                           got["pooler tanh"]])
        values = [torch.cat(v).float().cpu().numpy() for v in zip(*values)]
        logits = values[1] if part else values[-3]
        mask, predictions = encoded["attention_mask"].numpy().astype(np.uint8), logits.argmax(1)
        with open(out / f"bert_test_layer{first}_sst2_{name}_fp32.bin", "wb") as f:
            f.write(struct.pack("<8s9I", b"BRTBAT1\0", 3 if part else 2, first, 0 if part else 1, 256, T,
                                mask.sum(1).max(), width, 2, SEED))
            for v in (selected, labels, predictions):
                f.write(v.astype("<u4").tobytes())
            for v in (mask, *values):
                f.write(v.tobytes())
        real = labels < 2
        print(f"{name}: PyTorch accuracy {np.mean(predictions[real] == labels[real]):.6f} of {real.sum()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("steps", nargs="*", help="train, calibrate, fixture (default: all three)")
    parser.add_argument("--layer", type=int, default=0, help="the fixture's first layer (bench_bert layer <k>)")
    args = parser.parse_args()
    name, revision, data = MODELS[args.model]
    out = data / f"{name}-sst2/seed-42"
    for step in args.steps or ["train", "calibrate", "fixture"]:
        {"train": lambda: train(name, revision, out), "calibrate": lambda: calibrate(out),
         "fixture": lambda: fixtures(out, args.model == "base" and args.layer == 0, args.layer)}[step]()
