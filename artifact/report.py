#!/usr/bin/env python3
"""Prints a run's logs as the paper's tables, each value next to the paper's for the GPU named in the run's gpu.txt
(RTX 5090 or A100). Latencies count as reproduced within 5% of the paper's value (or faster), bandwidths and hit rates
within 5% (or higher); precision in bits within 0.5 bits; counts exactly.
Usage: python3 artifact/report.py artifact/results/<gpu> (or artifact/reference/<gpu>)"""

import csv
import re
import sys
from pathlib import Path

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results"
GPU_NAME = (RESULTS / "gpu.txt").read_text().strip() if (RESULTS / "gpu.txt").exists() else ""
GPU = 1 if "A100" in GPU_NAME else 0  # column of the paper's values: 0 RTX 5090, 1 A100


def log(name):
    path = RESULTS / f"{name}.log"
    return path.read_text(errors="replace") if path.exists() else ""


def num(name, pattern, group=1):
    match = re.search(pattern, log(name))
    return float(match.group(group).replace(",", "")) if match else None


def boot(name, label, field):  # field: ms, max, mean
    pattern = {"ms": r"warm mean\s+([\d.]+) ms", "max": r"max \S+ \(([-\d.]+) b\)", "mean": r"mean \S+ \(([-\d.]+) b\)"}[field]
    return num(name, rf"\[ BOOT \] {label}\s+.*?{pattern}")


def per(value, count):
    return value / count if value is not None else None


def tiling(limbs, k):
    return num("tiling", rf"\({limbs} Q limbs\), k = {k}: ([\d.]+) ms")


def breakdown(stage):  # seconds per input
    match = re.search(rf"^\s+{re.escape(stage)}\s+[\d.]+ ms\s+([\d.]+) ms per input", log("breakdown"), re.M)
    return float(match.group(1)) / 1e3 if match else None


def bert(name, field):  # the "Full BERT, prediction" row: latency (s), max and mean bits, sampled peak (GB)
    match = re.search(r"Full BERT, prediction\s+([\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([\d.]+)", log(name))
    if not match:
        return None
    return {"s": float(match.group(1)) / 1e3, "max": float(match.group(2)), "mean": float(match.group(3)),
            "peak": float(match.group(4))}[field]


def llama(name, field):  # the evaluation line: latency (s), per input (s), sampled peak (GB)
    match = re.search(r"Evaluation of \d+ layers for (\d+) inputs: ([\d.]+) ms; per input: ([\d.]+) ms; GPU peak ([\d.]+)",
                      log(name))
    if not match:
        return None
    return {"s": float(match.group(2)) / 1e3, "input": float(match.group(3)) / 1e3, "peak": float(match.group(4))}[field]


def ops(row, column):  # bench_ops: total (ms) or per unit (ms)
    match = re.search(rf"^{re.escape(row)}\s+\d+\s+([\d.]+)\s+([\d.]+)/", log("primitives"), re.M)
    return float(match.group(1 if column == "total" else 2)) if match else None


def stage(name):  # a bootstrap stage's GPU-event time, scaled so the stages sum to the host-clock total, as in Table 14
    times = [num("primitives", rf"{s} ([\d.]+)") for s in ("StC", "ScaleDown", "CtS", "EvalMod")]
    total = ops("Full bootstrap (complex xw)", "total")
    return None if None in times or total is None else num("primitives", rf"{name} ([\d.]+)") * total / sum(times)


def traffic(index, metric):  # Nsight Compute's value of one metric for the index-th profiled primitive
    rows = csv.DictReader(line for line in log("traffic").splitlines() if line.startswith('"'))
    values = [float(r["Metric Value"].replace(",", "")) for r in rows if r["ID"] == str(index) and r["Metric Name"] == metric]
    return values[0] if values else None


def dram(index):  # GB read and written
    parts = [traffic(index, f"dram__bytes_op_{op}.sum") for op in ("read", "write")]
    return None if None in parts else sum(parts) / 1e9


PRIMITIVES = ["HMult + relin + rescale", "PMult + rescale", "PCMM + rescale", "CCMM + relin + rescale", "Conjugate transpose"]


def bandwidth(index):  # TB/s: the bytes over the warm latency of Experiment 1 (GB per ms)
    gb, ms = dram(index), ops(PRIMITIVES[index], "total")
    return gb / ms if gb is not None and ms else None


# (row, measured, paper RTX 5090, paper A100, kind). Kinds: time (lower is better, 5%), higher (higher is better,
# 5%), bits (0.5 bits), value (5%), count (exact), perplexity (within 0.01), cpu (setup on the CPU: shown, not checked), accuracy (the fine-tuned
# model's, which another GPU can shift by a sentence: shown, not checked; the agreement rows check the encryption). Values are the paper's (camera-ready), A100 values
# only where the paper reports them.
TABLES = [
    ("Table 1 (bootstrap latency per RLWE slice): full complex xw bootstrap, ms per slice and max bits", "bootstrap", [
        ("n = 128, BERT parameters (ms/slice)", lambda: per(boot("bootstrap", "full_complex_xw", "ms"), 128), 6.67, 14.44, "time"),
        ("n = 128, precision (bits)", lambda: boot("bootstrap", "full_complex_xw", "max"), 19.4, 19.4, "bits"),
        ("n = 256 (ms/slice)", lambda: per(boot("bootstrap-n256", "full_complex_xw", "ms"), 256), 6.72, 15.73, "time"),
        ("n = 256, precision (bits)", lambda: boot("bootstrap-n256", "full_complex_xw", "max"), 19.2, 19.4, "bits"),
        ("Llama-3-8B parameters (ms/slice)", lambda: per(boot("bootstrap-llama", "full_complex_xw", "ms"), 128), 6.68, 14.42, "time"),
        ("Llama-3-8B parameters, precision (bits)", lambda: boot("bootstrap-llama", "full_complex_xw", "max"), 19.4, 19.4, "bits"),
    ]),
    ("Table 14 (latency of GL primitives): 19 Q limbs, ms per unit, and the bootstrap stages", "primitives", [
        ("HMult + relin + rescale (per slice)", lambda: ops("HMult + relin + rescale", "unit"), 0.117, None, "time"),
        ("PMult + rescale (per slice)", lambda: ops("PMult + rescale", "unit"), 0.048, None, "time"),
        ("PCMM + rescale (per matrix)", lambda: ops("PCMM + rescale", "unit"), 0.037, None, "time"),
        ("CCMM + relin + rescale (per matrix)", lambda: ops("CCMM + relin + rescale", "unit"), 0.183, None, "time"),
        ("Conjugate transpose (per matrix)", lambda: ops("Conjugate transpose", "unit"), 0.117, None, "time"),
        ("Full bootstrap, complex xw (per slice)", lambda: ops("Full bootstrap (complex xw)", "unit"), 6.67, 14.44, "time"),
        ("Bootstrap StC (ms)", lambda: stage("StC"), 54.4, None, "time"),
        ("Bootstrap CtS (ms)", lambda: stage("CtS"), 337.9, None, "time"),
        ("Bootstrap EvalMod (ms)", lambda: stage("EvalMod"), 459.9, None, "time"),
    ]),
    ("Table 2 (end-to-end BERT-base): 256 inputs of 128 tokens", "bert", [
        ("Latency of one pass (s)", lambda: bert("bert", "s"), 273.7, 640.3, "time"),
        ("Amortized per input (s)", lambda: per(bert("bert", "s"), 256), 1.07, 2.50, "time"),
        ("Logit difference precision, max (bits)", lambda: bert("bert", "max"), 8.70, None, "bits"),
        ("Logit difference precision, mean (bits)", lambda: bert("bert", "mean"), 10.36, None, "bits"),
        ("Prediction agreement with PyTorch (of 256)", lambda: num("bert", r"agreement (\d+)/"), 256, 256, "count"),
        ("Encrypted SST-2 accuracy (of 256)", lambda: num("bert", r"SST-2 accuracy (\d+)/"), 237, 237, "accuracy"),
    ]),
    ("Table 12 (memory traffic per primitive, RTX 5090, 19 Q limbs)", "traffic", [
        *[(f"{name}: DRAM traffic (GB)", lambda i=i: dram(i), gb, None, "value")
          for i, (name, gb) in enumerate(zip(PRIMITIVES, (13.2, 8.2, 12.3, 50.0, 34.9)))],
        *[(f"{name}: bandwidth (TB/s)", lambda i=i: bandwidth(i), tb, None, "higher")
          for i, (name, tb) in enumerate(zip(PRIMITIVES, (0.88, 1.32, 1.29, 1.07, 1.17)))],
        *[(f"{name}: L2 hit rate (%)", lambda i=i: traffic(i, "lts__t_sector_hit_rate.pct"), hit, None, "higher")
          for i, (name, hit) in enumerate(zip(PRIMITIVES, (73, 58, 50, 64, 56)))],
        *[(f"{name}: L1 hit rate (%)", lambda i=i: traffic(i, "l1tex__t_sector_hit_rate.pct"), hit, None, "higher")
          for i, (name, hit) in enumerate(zip(PRIMITIVES, (23, 38, 31, 36, 32)))],
    ]),
    ("Table 3 (SST-2 accuracy): the whole test split, 1,821 sentences", "accuracy", [
        ("Encrypted accuracy (correct of 1,821; 93.47%)", lambda: num("accuracy", r"encrypted accuracy (\d+)/"), 1702, 1702, "accuracy"),
        ("Plaintext accuracy (correct of 1,821; 93.47%)", lambda: num("accuracy", r"plaintext accuracy (\d+)/"), 1702, 1702, "accuracy"),
        ("Encrypted prediction matches PyTorch (of 1,821)", lambda: num("accuracy", r"Test split: .*agreement (\d+)/"), 1821, 1821, "count"),
    ]),
    ("Table 9 (per-operation time of BERT-base): s per input, our column", "breakdown", [
        (paper, lambda stage=stage: breakdown(stage), a, b, "time") for paper, stage, a, b in [
            ("Attn. layer (QKV projections)", "QKV projections", 0.050, 0.126),
            ("Attn. score", "attention scores", 0.028, 0.070),
            ("Softmax", "softmax", 0.118, 0.263),
            ("Attn. heads", "attention heads", 0.035, 0.079),
            ("MHA (output projection)", "output projection", 0.014, 0.035),
            ("LayerNorm1", "LayerNorm 1", 0.005, 0.007),
            ("FC1", "FC1", 0.036, 0.100),
            ("GELU", "GELU", 0.308, 0.748),
            ("FC2", "FC2", 0.019, 0.052),
            ("LayerNorm2", "LayerNorm 2", 0.005, 0.007),
            ("Pooler + cls.", "pooler + classifier", 0.006, 0.016),
            ("Sanitized prediction (in the Total; not a row in the paper)", "sanitized prediction", None, None),
            ("Bootstraps", "bootstraps", 0.451, 1.000),
            ("Total", "total", 1.074, 2.502)]]),
    ("Table 10 (client and server costs) and Table 11 (measured peak): BERT-base", "bert", [
        ("Keys, once per key (s)", lambda: num("bert", r"context and keys ([\d.]+) s"), 9.6, None, "cpu"),
        ("Model preparation, once (s)", lambda: num("bert", r"model preparation ([\d.]+) s"), 14.3, None, "cpu"),
        ("Encryption, per pass (s)", lambda: num("bert", r"input encryption ([\d.]+) s"), 2.7, None, "cpu"),
        ("Decryption, per pass (ms)", lambda: num("bert", r"Client decryption of the sanitized slice: ([\d.]+) ms"), 4.6, None, "cpu"),
        ("Evaluation keys (GB)", lambda: num("bert", r"keys ([\d.]+) GB"), 7.15, None, "value"),
        ("Sampled GPU peak (GB)", lambda: bert("bert", "peak"), 23.3, None, "value"),
    ]),
    ("Table 4 (Llama-3-8B) and Table 5 (scalability, RTX 5090): latency of one pass, sampled peak", "models", [
        ("BERT-base, 128 tokens, 256 inputs (s)", lambda: bert("bert", "s"), 273.7, None, "time"),
        ("BERT-large, 128 tokens, 256 inputs (s)", lambda: bert("bert-large", "s"), 718.1, None, "time"),
        ("BERT-large peak (GB)", lambda: bert("bert-large", "peak"), 26.5, None, "value"),
        ("BERT-base, 256 tokens, 126 inputs (s)", lambda: bert("bert-n256", "s"), 558.7, None, "time"),
        ("BERT-base, 256 tokens, peak (GB)", lambda: bert("bert-n256", "peak"), 31.2, None, "value"),
        ("BERT-large, 256 tokens, 126 inputs (s)", lambda: bert("bert-large-n256", "s"), 1398.6, None, "time"),
        ("BERT-large, 256 tokens, peak (GB)", lambda: bert("bert-large-n256", "peak"), 32.4, None, "value"),
        ("Llama-3-8B prefill, 16 inputs (s)", lambda: llama("llama-sanitize", "s"), 238.8, None, "time"),
        ("Llama-3-8B prefill, per input (s)", lambda: llama("llama-sanitize", "input"), 14.9, None, "time"),
        ("Llama-3-8B prefill peak (GB)", lambda: llama("llama-sanitize", "peak"), 27.2, None, "value"),
        ("Llama-3-8B decode, one pass (s)", lambda: num("generate", r"then ([\d.]+) s per decode pass"), 43.9, None, "time"),
        ("Llama-3-8B decode, per token per input (s)", lambda: num("generate", r"\(([\d.]+) s per token per input\)"), 2.74, None, "time"),
        ("Llama-3-8B decode peak (GB)", lambda: llama("generate", "peak"), 31.2, None, "value"),
    ]),
    ("Section 4.5 (scalability): Llama-3-8B quality on 16 WikiText-2 windows", "llama", [
        ("Perplexity of the decrypted logits", lambda: num("llama", r"decrypted logits ([\d.]+)"), 11.9425, None, "perplexity"),
        ("Perplexity of the FP16 model", lambda: num("llama", r"FP16 model ([\d.]+)"), 11.9421, None, "perplexity"),
        ("Sanitized next token matches the FP16 argmax (of 16)", lambda: num("llama-sanitize", r"after the prompt: (\d+) of"), 16, None, "count"),
    ]),
    ("Table 13 (BERT-base at two scales)", "scale31", [
        ("2^35 (grafted): latency (s)", lambda: bert("bert", "s"), 273.7, None, "time"),
        ("2^31 (sprout-free): latency (s)", lambda: bert("scale31", "s"), 228.5, None, "time"),
        ("2^31: logit difference precision, max (bits)", lambda: bert("scale31", "max"), -94.2, None, "bits"),
        ("2^31: sampled peak (GB)", lambda: bert("scale31", "peak"), 19.5, None, "value"),
    ]),
    ("Table 6 (ablation, RTX 5090)", "ablation", [
        ("Tiling, HMult, 6 limbs, kappa = 4 (ms)", lambda: tiling(6, 4), 5.16, None, "time"),
        ("Tiling, HMult, 6 limbs, untiled (ms)", lambda: tiling(6, 128), 7.37, None, "time"),
        ("Tiling, HMult, 6 limbs, kappa = 1 (ms)", lambda: tiling(6, 1), 13.7, None, "time"),
        ("Tiling, HMult, 16 limbs, kappa = 2 (ms)", lambda: tiling(16, 2), 12.7, None, "time"),
        ("Tiling, HMult, 16 limbs, untiled (ms)", lambda: tiling(16, 128), 19.0, None, "time"),
        ("Tiling, HMult, 19 limbs, kappa = 2 (ms)", lambda: tiling(19, 2), 15.1, None, "time"),
        ("Tiling, HMult, 19 limbs, untiled (ms)", lambda: tiling(19, 128), 22.9, None, "time"),
        ("Y-decoded output (xw): bootstrap max bits", lambda: boot("bootstrap", "full_complex_xw", "max"), 19.4, None, "bits"),
        ("Without (xyw): bootstrap max bits", lambda: boot("bootstrap", "full_complex_xyw", "max"), 16.5, None, "bits"),
        ("W BSGS babies, B = 32: bootstrap (ms)", lambda: boot("bootstrap", "full_complex_xw", "ms"), 854, None, "time"),
        ("W BSGS babies, B = 64: bootstrap (ms)", lambda: boot("bootstrap-babies64", "full_complex_xw", "ms"), 866, None, "time"),
        ("W BSGS babies, B = 32: bootstrap memory (GB)", lambda: num("bootstrap", r"\[ MEM  \] full_complex_xw\s+pool high used/reserved ([\d.]+) GB"), 9.9, None, "value"),
        ("W BSGS babies, B = 64: bootstrap memory (GB)", lambda: num("bootstrap-babies64", r"\[ MEM  \] full_complex_xw\s+pool high used/reserved ([\d.]+) GB"), 12.1, None, "value"),
        ("Seeded keys: key memory (GB)", lambda: num("bert", r"keys ([\d.]+) GB"), 7.15, None, "value"),
        ("Grafting, 2^35: logit precision, max (bits)", lambda: bert("bert", "max"), 8.7, None, "bits"),
    ]),
]


def verdict(measured, paper, kind):
    if measured is None:
        return "not run"
    if paper is None:
        return ""
    if kind == "accuracy":
        return "ok" if measured == paper else "depends on the fine-tuned model, not checked"
    if kind == "count":
        return "ok" if measured == paper else "differs"
    if kind == "perplexity":
        return "ok" if abs(measured - paper) <= 0.01 else f"{measured - paper:+.4f}"
    if kind == "bits":
        return "ok" if abs(measured - paper) <= 0.5 else f"{measured - paper:+.1f} bits"
    change = (measured - paper) / abs(paper) * 100
    if kind == "cpu":  # setup on the CPU (the paper: 64 threads of a Threadripper 7970X), so not checked
        return f"{change:+.1f}%, CPU-bound, not checked"
    if kind == "time" and change <= 5 or kind == "higher" and change >= -5:  # faster, or a higher bandwidth or hit rate, passes
        return "ok"
    return "ok" if abs(change) <= 5 else f"{change:+.1f}%"


def fmt(value):
    if value is None:
        return "-"
    return f"{value:.0f}" if value == int(value) and abs(value) >= 100 else f"{value:.6g}"


print(f"GPU: {GPU_NAME or 'unknown (artifact/results/gpu.txt missing)'}; compared with the paper's "
      f"{'A100' if GPU else 'RTX 5090'} values.\n")
counts = {"ok": 0, "differ": 0}
for title, _, rows in TABLES:
    if GPU and title.startswith("Table 6 "):  # the A100 takes B = 64 and wider tiles by default: these rows do not apply
        continue
    lines = []
    for row, measure, *paper, kind in rows:
        try:  # a value a log holds in an unexpected form (for example Nsight Compute's n/a) spoils only its row
            measured, unread = measure(), False
        except (KeyError, ValueError, IndexError, TypeError):
            measured, unread = None, True
        expected = paper[GPU]
        if measured is None and expected is None and not unread:
            continue
        mark = "could not read" if unread else verdict(measured, expected, kind)
        if measured is not None and expected is not None and kind not in ("cpu", "accuracy"):
            counts["ok" if mark.startswith("ok") else "differ"] += 1
        elif unread:
            counts["differ"] += 1
        lines.append(f"| {row} | {fmt(measured)} | {fmt(expected)} | {mark} |")
    if any("| not run |" not in line for line in lines):
        print(f"### {title}\n\n| Result | Measured | Paper | |\n|---|---|---|---|")
        print("\n".join(lines) + "\n")
if any(counts.values()):
    print(f"Summary: {counts['ok']} of {sum(counts.values())} values compared with the paper are within the tolerance "
          f"(latency within 5% or faster, bandwidth and hit rates within 5% or higher, precision within 0.5 bits, memory within 5%, perplexity within 0.01, counts equal); "
          f"{counts['differ']} differ.")
if not any(RESULTS.glob("*.log")):
    print(f"No logs in {RESULTS}: run artifact/run.sh first.")
