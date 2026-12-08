# Artifact Appendix

Paper title: **Terrazzo: Memory-Aware GPU Framework for Private Transformer Inference**

Requested Badge(s):
  - [x] **Available**
  - [x] **Functional**
  - [x] **Reproduced**

## Description

Paper: Rostin Shokri and Nektarios Georgios Tsoutsos, "Terrazzo: Memory-Aware
GPU Framework for Private Transformer Inference", PoPETs 2027.

The artifact is the code of the paper's framework:
- `src/gl`: a C++/CUDA library for the GL homomorphic encryption scheme on
  NVIDIA GPUs, with its front API in `src/gl/api/gl_api.hpp`;
- `src/gl/ai`: encrypted BERT-base, BERT-large and Llama-3-8B, written
  against that API;
- `bench/`: one program per measured result.

`artifact/run.sh` runs the paper's experiments, and `artifact/report.py`
prints their results as the paper's tables, next to the paper's values. Every
measured result of the paper comes from this code.

### Security/Privacy Issues and Ethical Concerns

None. The artifact disables no security mechanism and involves no human data.
It downloads public models and datasets from Hugging Face; Llama-3-8B is under
the Meta Llama 3 Community License. Only the optional memory traffic
experiment needs GPU performance counters, which Linux reserves for
administrators by default.

## Basic Requirements

### Hardware Requirements

- **GPU.** An NVIDIA GPU of compute capability 8.0 or newer.
  - GPU memory: 12 GiB for the test and the bootstraps at n = 128, 16 GiB
    for the whole bootstrap experiment (n = 256 and 64 baby steps), 26 GiB for
    the primitives and BERT-base, 30 GiB for BERT-large and Llama-3-8B, 32 GiB
    for BERT on n = 256.
  - GPUs with less than 64 MiB of L2, such as the A100, take wider bootstrap
    tiles and 64 W baby steps (the paper's Appendix D), so the bootstraps
    need 18 GiB, or 20 GiB at n = 256.
  - An RTX 5090 or an A100 80GB runs every experiment; both can be rented by
    the hour.
- **CPU.** At least 2 threads. The GPU timings do not depend on the CPU;
  setup uses every thread.
- **Host memory.** 64 GB, or 80 GB for Llama-3-8B.
- **Reduced scale.** The `quick` set takes about 45 minutes on an RTX 5090
  instead of 4 hours. It skips the whole SST-2 test split, BERT-large, BERT on
  n = 256 and the memory traffic profile, and generates 8 Llama-3-8B tokens
  instead of 128.
- **Machines of the paper.**
  - NVIDIA RTX 5090 (32 GiB) with an AMD Threadripper 7970X (32 cores),
    169 GB of memory, Ubuntu 24.04 under WSL2, NVIDIA driver 610.88.
  - NVIDIA A100 80GB PCIe, rented on vast.ai.

### Software Requirements

1. **OS.** Linux on x86-64; we used Ubuntu 24.04. The CUDA build and the
   scripts are for Linux only.
2. **OS packages** (Ubuntu 24.04 versions): `clang-18` 18.1.3 and
   `libomp-18-dev` (the compiler of the paper's results), `build-essential`
   (g++ 13.3), `cmake` 3.28.3, `libgmp-dev` 6.3.0, `libopenblas-dev` 0.3.26,
   `nlohmann-json3-dev` 3.11.3, `python3` 3.12.3 and `python3-venv`. You also
   need the CUDA 13.0.3 toolkit (nvcc 13.0.88, with Nsight Compute 2025.3) and
   an NVIDIA driver for CUDA 13.0.
3. **Packaging.** The `Dockerfile` installs all of the above. Its base image is
   `nvidia/cuda:13.0.3-devel-ubuntu24.04`, pinned by digest, and its Ubuntu
   packages come from Ubuntu's archive snapshot of 2026-11-30, so every build
   gets the versions listed above. It needs Docker
   19.03 or later and the NVIDIA Container Toolkit. The paper's results were
   measured natively, with the same versions.
4. **Languages.** C++20 and CUDA C++, built with clang 18.1.3 and nvcc
   13.0.88. Python 3.12.3 is used for the model data only.
5. **Python packages.** Pinned in `src/gl/ai/python/requirements.txt`:
   PyTorch 2.13.0, Transformers 5.15.1, Datasets 5.0.1, safetensors 0.8.0,
   Accelerate 1.14.0 and NumPy 2.5.2.
6. **Models.** `bench/prepare_*.sh` downloads them at pinned revisions:
   - BERT-base and BERT-large (`google-bert`), fine-tuned on SST-2 by the
     script;
   - Llama-3-8B, from an ungated mirror, so no account is needed; the bytes of
     every downloaded file are checked against the SHA-256 of Meta's release.
7. **Datasets.** The same scripts download GLUE SST-2, the SST-2 test split
   (1,821 sentences) and WikiText-2.

### Estimated Time and Storage Consumption

- **Human time:** about 30 minutes.
- **Compute time:**
  - the build: a few minutes;
  - the model data: about 45 minutes on an RTX 5090 (BERT-base alone: 10 minutes, or 20 on an A100);
  - the `rtx5090` set: 4 hours on an RTX 5090;
  - the `a100` set: about 30 minutes on an A100 (BERT-base data only);
  - the `quick` set: 45 minutes on an RTX 5090.
- **Disk:** about 30 GB for the model data (19 GB of it Llama-3-8B) and the Python packages, and
  15 GB for the Docker image.

## Environment

### Accessibility

https://github.com/TrustworthyComputing/Terrazzo/tree/main (MIT license).

### Set Up the Environment

```bash
git clone https://github.com/TrustworthyComputing/Terrazzo.git
cd Terrazzo
```

With Docker:

```bash
docker build -t terrazzo .
docker run --rm -it --gpus all --ipc=host -v ${PWD}:/workspaces/terrazzo -w /workspaces/terrazzo terrazzo bash
```

The last command opens a shell inside the container, in your clone (mounted, so
the results land in it). Run the commands from
[Testing the Environment](#testing-the-environment) on in that shell.

Or natively on Ubuntu 24.04, with the CUDA 13.0 toolkit installed:

```bash
sudo apt install build-essential clang-18 libomp-18-dev cmake git libgmp-dev libopenblas-dev nlohmann-json3-dev python3-venv
export CC=clang-18 CXX=clang++-18
python3 -m venv .venv/bert-gl-preprocess
.venv/bert-gl-preprocess/bin/pip install -r src/gl/ai/python/requirements.txt
```

### Testing the Environment

```bash
artifact/run.sh test
```

This command builds the code (a few minutes) and runs the paper's full complex
bootstrap (20 seconds). It ends with lines like these, from an RTX 5090:

```
[ BOOT ] full_complex_xw        warm mean    842.8 ms | max 1.271e-06 (19.59 b) | mean 1.905e-07 (22.32 b)
[ MEM  ] full_complex_xw        pool high used/reserved 9.91 GB/10.40 GB
GPU BOOTSTRAP PASSED
```

`GPU BOOTSTRAP PASSED` means the bootstrap ran and decrypted correctly. On an
RTX 5090, Table 1 gives 853.8 ms at 19.4 bits: your run should be within 5% of
the time and 0.5 bits of the precision. The `bootstrap` experiment checks these
in `report.md`.

## Artifact Evaluation

### Main Results and Claims

Values are for the RTX 5090; A100 values are in parentheses where the paper
gives them.

#### Main Result 1: Fast, precise bootstrapping

A full complex bootstrap refreshes all n = 128 slices of a ciphertext in 6.67
ms per slice (14.44 ms), at 19.4 bits of precision. Table 1;
[Experiments 1 and 2](#experiment-1-primitives).

#### Main Result 2: Fast primitives near the DRAM bandwidth

HMult takes 0.117 ms per slice; PCMM, CCMM and the conjugate transpose take
0.037, 0.183, and 0.117 ms per matrix (reflecting a post-submission CCMM kernel
optimization for the camera-ready version; the initial submission reported
0.272 ms). Each primitive reads and writes 8 to 50 GB of DRAM at up to 1.32
TB/s. Tables 12 and 14;
[Experiments 1 and 12](#experiment-1-primitives).

#### Main Result 3: End-to-end BERT-base

Encrypted BERT-base classifies 256 SST-2 inputs in 273.7 s (640.3 s), 1.07 s
per input. Its predictions match PyTorch's on all 256 inputs, using 23.3 GB of
GPU memory. On the whole test split, its accuracy equals the plaintext model's
(93.47%). Tables 2, 3, 9, 10 and 11;
[Experiments 3, 4 and 11](#experiment-3-bert-base).

#### Main Result 4: Scalability

As the model grows from BERT-base to Llama-3-8B and inputs from 128 to 256
tokens, the latency grows with the work, and the GPU peak stays within the RTX
5090's 32 GiB:

- BERT-large takes 718.1 s for 256 inputs.
- BERT on n = 256 (256-token inputs) takes 558.7 s for BERT-base and 1,398.6
  s for BERT-large.
- Llama-3-8B prefills 16 inputs in 238.8 s, and its encrypted perplexity
  matches the FP16 model's (11.9425 against 11.9421).
- Each Llama-3-8B decode pass takes 43.9 s.

Tables 4 and 5; [Experiments 5 to 8](#experiment-5-bert-large).

#### Main Result 5: Each optimization pays off

- Slice tiling makes HMult 1.4 to 2.7 times faster.
- The Y-decoded output gains 2.9 bits of bootstrap precision.
- 32 W baby steps are faster and use less memory than 64.
- Without grafting, BERT-base's logits are lost.

Tables 6 and 13; [Experiments 2, 9 and 10](#experiment-9-slice-tiling).

### Experiments

First prepare the model data, once. On an A100 (the `a100` set), BERT-base
only (about 20 minutes):

```bash
bench/prepare_bert.sh base
```

On an RTX 5090 (the `rtx5090` set), all three (about 45 minutes); `quick`
needs only BERT-base and Llama-3-8B:

```bash
bench/prepare_bert.sh base
bench/prepare_bert.sh large
bench/prepare_llama.sh
```

Each experiment is one `artifact/run.sh` argument. These presets run several
at once:

```bash
artifact/run.sh rtx5090   # on an RTX 5090: every experiment, about 4 hours (run it inside tmux or screen)
artifact/run.sh a100      # on an A100: the paper's A100 results (Experiments 2 to 4), about 30 minutes
artifact/run.sh quick     # a reduced rtx5090 set: about 45 minutes on an RTX 5090
```

With Docker, start tmux or screen before `docker run`, so that a dropped
connection does not end the container's shell.

`quick` is the shortened `rtx5090` set:
- **It leaves out** Experiments 5, 6, 11 and 12: BERT-large, BERT on n = 256,
  the whole SST-2 test split, and the memory traffic profile, which needs GPU
  performance counters.
- **It runs Experiment 8** with 8 generated tokens instead of 128. Every decode
  pass is the same, so the time per pass still shows.
- **It needs no BERT-large data.**

Each run writes to `artifact/results/<gpu>/`, a folder named after the
detected GPU (for example `rtx-5090` or `a100-80gb-pcie`):
- **the terminal:** each experiment's key lines, then the tables;
- **`<experiment>.log`:** each bench's full output;
- **`report.md`:** the paper's tables, rewritten after every experiment. It
  ends with a count of the values within tolerance.
  `python3 artifact/report.py artifact/results/<gpu>` rebuilds it from the logs.
- **`SHA256SUMS`:** the SHA-256 of every output, printed as the run's last
  lines. `sha256sum -c SHA256SUMS` checks the files later.

In `report.md`, each measured value stands next to the paper's for your GPU:
the RTX 5090 values, or the A100's on an A100. A value is `ok` when it is
within tolerance:
- a latency within 5% of the paper's, or faster;
- a bandwidth or hit rate within 5% of the paper's, or higher;
- a precision within 0.5 bits;
- a memory size within 5%;
- a perplexity within 0.01;
- a count equal to the paper's.

Table 10's setup times run on the CPU, so the report shows them but does not
check them (see [Limitations](#limitations)). It shows the SST-2 accuracies
without checking them either: they belong to the fine-tuned model, which
another GPU can shift by a sentence. The agreement with PyTorch on the same
model is what tests the encryption, and it must be exact. For example, with the paper's
values:

```
| HMult + relin + rescale (per slice) | 0.117 | 0.117 | ok |
| Full bootstrap, complex xw (per slice) | 6.67 | 6.67 | ok |
| Tiling, HMult, 6 limbs, kappa = 4 (ms) | 5.16 | 5.16 | ok |
```

Times below are on the RTX 5090.

| Experiment | `run.sh` argument | Time | Paper |
|---|---|---|---|
| 1. Primitives | `primitives` | 1 min | Table 14 |
| 2. Bootstraps | `bootstrap` | 2 min | Tables 1 and 6 |
| 3. BERT-base | `bert` | 6 min | Tables 2, 6, 10 and 11 |
| 4. BERT-base per operation | `breakdown` | 6 min | Table 9 |
| 5. BERT-large | `bert-large` | 13 min | Table 5 |
| 6. BERT on n = 256 | `bert-n256 bert-large-n256` | 33 min | Table 5 |
| 7. Llama-3-8B prefill | `llama llama-sanitize` | 13 min | Tables 4 and 5, Section 4.5 |
| 8. Llama-3-8B generation | `generate` | 2 h | Tables 4 and 5 |
| 9. Slice tiling | `tiling` | 1 min | Table 6 |
| 10. BERT-base at scale 2^31 | `scale31` | 4 min | Tables 6 and 13 |
| 11. SST-2 test split | `accuracy` | 40 min | Table 3 |
| 12. Memory traffic | `traffic` | 2 min | Table 12 |

#### Experiment 1: Primitives

- Time: 1 human-minute + 1 compute-minute.

```bash
artifact/run.sh primitives
```

HMult, PMult, PCMM, CCMM and the conjugate transpose at 19 Q limbs. Each is
captured as a CUDA graph and timed by its replays, so the time is the GPU's
alone. A full bootstrap and its stages are timed as well. Expected result:
Table 14 in `report.md`, each latency within 5% of the paper's. Supports Main
Results 1 and 2.

#### Experiment 2: Bootstraps

- Time: 1 human-minute + 2 compute-minutes.

```bash
artifact/run.sh bootstrap
```

Real and complex bootstraps with `xw` and `xyw` output, with 64 W baby steps,
at Llama-3-8B's parameters, and on n = 256. Each reports its latency, its
precision against the input, and its memory. Expected result: Table 1 (6.67 ms
per slice at 19.4 bits) and the bootstrap rows of Table 6. Supports Main
Results 1 and 5.

#### Experiment 3: BERT-base

- Time: 1 human-minute + 6 compute-minutes.

```bash
artifact/run.sh bert
```

Generates the keys, prepares the model and encrypts 256 SST-2 inputs. Then
makes one encrypted pass ending in the sanitized prediction, decrypts it, and
checks it against PyTorch. Expected result: Tables 2, 10 and 11: 273.7 s per
pass, PyTorch agreement 256/256, a 23.3 GB GPU peak. Supports Main Result 3.

#### Experiment 4: BERT-base per operation

- Time: 1 human-minute + 6 compute-minutes.

```bash
artifact/run.sh breakdown
```

The same pass, timed per operation over the 12 layers. Expected result: Table
9: bootstraps 0.451 s and GELU 0.308 s of 1.074 s per input. Supports Main
Result 3.

#### Experiment 5: BERT-large

- Time: 1 human-minute + 13 compute-minutes.

```bash
artifact/run.sh bert-large
```

Experiment 3 on BERT-large. Expected result: Table 5: 718.1 s per pass,
PyTorch agreement 256/256. Supports Main Result 4.

#### Experiment 6: BERT on n = 256

- Time: 1 human-minute + 33 compute-minutes.

```bash
artifact/run.sh bert-n256 bert-large-n256
```

BERT-base and BERT-large on the n = 256 ring: 126 inputs of 256 tokens. Needs
32 GiB of GPU memory. Expected result: Table 5: 558.7 s and 1,398.6 s per pass,
PyTorch agreement 126/126. Supports Main Result 4.

#### Experiment 7: Llama-3-8B prefill

- Time: 1 human-minute + 13 compute-minutes.
- Storage: 19 GB (the Llama-3-8B data).

```bash
artifact/run.sh llama llama-sanitize
```

The 32 layers and the LM head on 16 inputs of 128 tokens. One run decrypts the
logits for the perplexity. The other ends in the sanitized next token, checked
against the FP16 model. Expected result: Tables 4 and 5: 238.8 s per pass,
perplexity 11.9425 against the FP16 model's 11.9421, next token 16/16.
Supports Main Result 4.

#### Experiment 8: Llama-3-8B generation

- Time: 1 human-minute + 2 compute-hours, or 12 compute-minutes with `GENERATE_TOKENS=8` (as in `quick`).
- Storage: 19 GB (the Llama-3-8B data).

```bash
artifact/run.sh generate
```

Generates 128 sanitized tokens per input, and reports the time per decode
pass. Expected result: Tables 4 and 5: 43.9 s per decode pass. Supports Main
Result 4.

#### Experiment 9: Slice tiling

- Time: 1 human-minute + 1 compute-minute.

```bash
artifact/run.sh tiling
```

HMult on tiles of 1, 2, 4 and 128 slices at 6, 16 and 19 Q limbs, timed as
graph replays. Expected result: The tiling rows of Table 6: tiles of 2 or 4
slices are the fastest. Supports Main Result 5.

#### Experiment 10: BERT-base at scale 2^31

- Time: 1 human-minute + 4 compute-minutes.

```bash
artifact/run.sh scale31
```

BERT-base without grafting, at scale 2^31. Expected result: Tables 6 and 13:
the decrypted logits are lost (about -94 bits). Supports Main Result 5.

#### Experiment 11: SST-2 test split

- Time: 1 human-minute + 40 compute-minutes.

```bash
artifact/run.sh accuracy
```

All 1,821 test sentences, in 8 passes. Expected result: Table 3: encrypted and
plaintext accuracy 93.47%, PyTorch agreement 1,821/1,821. Supports Main Result
3.

#### Experiment 12: Memory traffic

- Time: 1 human-minute + 2 compute-minutes.

```bash
artifact/run.sh traffic
```

Each primitive's DRAM traffic and its L1 and L2 hit rates, from Nsight
Compute. Run it after Experiment 1, whose latencies give the bandwidth. It
needs GPU performance counters. Expected result: Table 12: 8 to 50 GB of DRAM
traffic per primitive. Supports Main Result 2.

## Limitations

- **The GPU sets the absolute times.** On a GPU other than the RTX 5090 or
  the A100, only the trends within each table should hold. Times vary a few
  percent between runs, so a single miss of the 5% band usually passes on a
  rerun.
- **The CPU sets the setup times.** Table 10's key generation, model
  preparation, encryption and decryption times run on the CPU. They were
  measured on the paper's AMD Threadripper 7970X with all its 64 threads, so
  they differ on another CPU.
- **Fine-tuning may differ on another GPU.** The fine-tuned weights can then
  differ slightly, which can move the accuracy counts by a few inputs. The
  agreement with PyTorch on every input still holds.
- **Some rows are not measured here.** Other systems' rows in Tables 1 to 4,
  15 and 16 are their published numbers. The modeled rows of Tables 6 and 11
  describe configurations this code does not implement.
- **Memory traffic** needs GPU performance counters, which rented machines
  may not expose.

None of these limits touches the paper's claims, which rest on the measured
rows: the artifact reproduces every one of them, from the same commands that
produced the paper.

## Notes on Reusability

The library is not tied to the paper's models. It plans the modulus chain and
the keys for any depth, scale, gadget rank (dnum 1 to 6) and ring
(n = 128 or 256). Its front API offers encryption, arithmetic, matrix
products, rotations and bootstraps.

The model layer, `src/gl/ai`, uses only that API, so other transformers can
be built from its linear, attention, LayerNorm, softmax and GELU blocks, as
BERT and Llama-3-8B are. Each `bench/` program is a short, complete example
of one use.
