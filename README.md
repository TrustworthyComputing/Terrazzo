# Terrazzo: Memory-Aware GPU Framework for Private Transformer Inference

The code of [our paper](https://eprint.iacr.org/2026/1870) (IACR ePrint
2026/1870; to appear in PoPETs 2027):
- `src/gl`: a C++/CUDA library for the GL (Gentry-Lee) homomorphic encryption
  scheme on NVIDIA GPUs, with its front API in `src/gl/api/gl_api.hpp`;
- `src/gl/ai`: encrypted BERT-base, BERT-large and Llama-3-8B, written against
  that API;
- `bench/`: one program per result in the paper.

To reproduce the paper, follow [`artifact/README.md`](artifact/README.md).
`artifact/run.sh` runs the experiments and prints the paper's tables, each
value next to the paper's.

## Requirements

- **GPU.** An NVIDIA GPU of compute capability 8.0 or newer, with 12 GiB of
  memory (bootstraps at n = 128) to 32 GiB (BERT on n = 256). The paper used an RTX 5090
  and an A100 80GB.
- **CPU and memory.** Linux on x86-64, with at least 2 CPU threads and 64 GB of
  memory (80 GB for Llama-3-8B generation).
- **Software.** The CUDA 13 toolkit, CMake 3.24 or later, a C++20 compiler
  with OpenMP (the paper used clang 18), GMP, OpenBLAS and nlohmann-json
  3.11.3, and Python 3.12 for the model data.

The `Dockerfile` installs all of the software. Or on Ubuntu 24.04, with the
CUDA toolkit installed:

```bash
sudo apt install build-essential clang-18 libomp-18-dev cmake git libgmp-dev libopenblas-dev nlohmann-json3-dev python3-venv
export CC=clang-18 CXX=clang++-18
python3 -m venv .venv/bert-gl-preprocess
.venv/bert-gl-preprocess/bin/pip install -r src/gl/ai/python/requirements.txt
```

## Build

```bash
cmake -S . -B build
cmake --build build --parallel $(nproc)
```

This is a Release build for the machine's GPUs. The benches use CUDA device 0;
set `CUDA_VISIBLE_DEVICES` to pick another.

## Model data

The model benches read data that is not in git. These scripts make it once:

```bash
bench/prepare_bert.sh base    # BERT-base: fine-tuned on SST-2 (seed 42), calibrated, test fixtures
bench/prepare_bert.sh large   # BERT-large: the same
bench/prepare_llama.sh        # Llama-3-8B: weights (bytes checked against Meta's SHA-256), calibration, test batch
```

Fine-tuning is deterministic on a given GPU and software stack. Another GPU
model can change the weights' last bits, and with them an accuracy count by a
sentence or two.

## Benchmarks

Run the benches from the repository root. Times are on the RTX 5090.

| Command | Measures | Paper | Time |
|---|---|---|---|
| `build/bench_ops` | HMult, PMult, PCMM, CCMM, conjugate transpose, bootstrap stages | Tables 12, 14 | 1 min |
| `build/bench_bootstrap` | real and complex bootstraps, `xw` and `xyw` output | Tables 1, 6 | 1 min |
| `build/bench_bootstrap n256` | the same on n = 256 | Table 1 | 1 min |
| `build/bench_bootstrap llama complex xw` | at Llama-3-8B's parameters | Table 1 | 1 min |
| `build/bench_bootstrap babies 64 complex xw` | 64 W baby steps | Table 6 | 1 min |
| `build/bench_tiling` | HMult on tiles of 1, 2, 4 and 128 slices | Table 6 | 1 min |
| `build/bench_bert` | BERT-base end to end, 256 inputs | Tables 2, 10, 11 | 6 min |
| `build/bench_bert breakdown` | the same, per operation | Table 9 | 6 min |
| `build/bench_bert split` | the whole SST-2 test split | Table 3 | 40 min |
| `build/bench_bert scale 31 unsanitized` | BERT-base without grafting | Tables 6, 13 | 4 min |
| `build/bench_bert large` | BERT-large | Table 5 | 13 min |
| `build/bench_bert n256`, `build/bench_bert large n256` | 256-token inputs | Table 5 | 10, 23 min |
| `build/bench_llama`, `build/bench_llama sanitize` | Llama-3-8B prefill: perplexity, sanitized next token | Tables 4, 5 | 7 min each |
| `build/bench_llama generate` | 128 generated tokens per input | Tables 4, 5 | 2 h |

**How they measure:**
- **Primitives:** the mean of 10 replays of a captured CUDA graph, less a graph
  that only clones the inputs. This is the GPU's time alone.
- **Bootstraps:** the mean of 10 warm calls.
- **Models:** one run on a preheated GPU.
- **Precision:** -log2 of the maximum and of the mean absolute error, against
  the cleartext result.

**Other options:**
- `bench_bert` combines `large`, `n256`, a mode (`breakdown`, `split`,
  `layer <k>`), `unsanitized`, `scale <bits>` and a model directory.
- `bench_llama layers <count>` runs only the first layers.
- `bench_ops n256` runs the primitives on n = 256. It needs more than 32 GiB of
  GPU memory.

Memory traffic (Table 12) needs GPU performance counters:

```bash
ncu --replay-mode app-range --cache-control all --print-units base --csv \
    --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct \
    build/bench_ops > build/ncu_ops.csv
```

## Prior work implemented in our codebase

- **Sign by composite minimax polynomials (`gl_ai_argmax`):** Lee, Lee, No and
  Kim, ePrint 2020/834.
- **Argmax:** pairwise differences (`gl_private_argmax`) from Phoenix
  (Jovanovic et al., CCS 2022); the knockout tournament of Masalha et al.,
  PoPETs 2026.
- **Noise cleaning (`gl_clean_inplace`):** Li, Hong and Wei, ePrint 2026/2675.
- **Flood-and-round sanitization (`gl_sanitize_inplace`):** Passelègue and
  Stehlé, ASIACRYPT 2024, with Karney's exact Gaussian sampling (ACM TOMS 2016).
- **Softmax by normalize-and-square:** Cho et al., CCS 2024.
- **Vector-matrix products on slices (`gl_slice_linear`):** the diagonal method
  with baby-step/giant-step grouping (Halevi and Shoup; Jiang et al.).
- **Llama-3-8B:**
  - the attention-sink prefix (Xiao et al., ICLR 2024);
  - QuaRot's Hadamard rotations.
- **The Galois split of the big key switch:** J. H. Park, EUROCRYPT 2025
  (ePrint 2025/448, Algorithm 2).
- **Security bounds (`gl_params.cpp`):** Hou, Jiang and Ogilvie, CRYPTO 2026
  (ePrint 2026/279 and 2026/366), and the Lattice Estimator (commit 6019056).

## License

MIT; see [`LICENSE`](LICENSE).

## How to cite

```bibtex
@article{terrazzo2027,
  title   = {Terrazzo: Memory-Aware {GPU} Framework for Private Transformer Inference},
  author  = {Shokri, Rostin and Tsoutsos, Nektarios Georgios},
  journal = {Proceedings on Privacy Enhancing Technologies},
  volume  = {2027},
  number  = {2},
  year    = {2027}
}
```
