#!/usr/bin/env bash
# Runs the paper's experiments and prints their results as the paper's tables (artifact/report.py).
#
#   artifact/run.sh [experiment ...]       default: quick
#
# Experiments: test primitives bootstrap tiling bert breakdown scale31 accuracy bert-large bert-n256 bert-large-n256
# llama llama-sanitize generate traffic. Sets: rtx5090 (every experiment the paper reports on the RTX 5090, about 4
# hours), a100 (those it reports on the A100, about 30 minutes there) and quick (a reduced rtx5090 set, about 45 minutes).
# GENERATE_TOKENS sets the generation length (128; quick: 8). Results go to artifact/results/<gpu>/: each experiment's
# full output to <experiment>.log, the paper's tables with each value next to the paper's to report.md (rewritten after
# every experiment), and the SHA-256 of every output to SHA256SUMS, printed last. CUDA_VISIBLE_DEVICES picks the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES:-0}" | head -n 1)
slug=$(echo "${gpu%%,*}" | tr '[:upper:]' '[:lower:]' | sed -E 's/nvidia |geforce //g; s/[^a-z0-9]+/-/g; s/-$//')
results=artifact/results/$slug
mkdir -p "$results"
echo "$gpu" > "$results/gpu.txt"
echo "GPU: $gpu (results in $results)"

bert_base=src/gl/ai/bert/data/bert-base-uncased-sst2/seed-42
bert_large=src/gl/ai/bert-large/data/bert-large-uncased-sst2/seed-42
llama=src/gl/ai/llama3-8b/data/meta-llama-3-8b
quick=(primitives bootstrap tiling bert breakdown scale31 llama llama-sanitize generate)
rtx5090=(primitives bootstrap tiling bert breakdown scale31 accuracy bert-large bert-n256 bert-large-n256 llama
         llama-sanitize generate traffic)
a100=(bootstrap bert breakdown)

requested=("${@:-quick}")
experiments=()
failed=()
declare -A skipped=()  # prepare command -> the experiments skipped for want of its data
for name in "${requested[@]}"; do
    case $name in
        quick) experiments+=("${quick[@]}"); : "${GENERATE_TOKENS:=8}" ;;
        rtx5090) experiments+=("${rtx5090[@]}") ;;
        a100) experiments+=("${a100[@]}") ;;
        *) experiments+=("$name") ;;
    esac
done
tokens=${GENERATE_TOKENS:-128}

cmake -S . -B build > /dev/null
cmake --build build --parallel "$(nproc)" > "$results/build.log"

needs() {  # a model's data, made by bench/prepare_*.sh
    if [ ! -f "$1/$2" ]; then
        echo "missing $1/$2: run $3 first" >&2
        skipped[$3]+=" $name"
        return 1
    fi
}

run() {  # experiment name, command...
    local name=$1 status=0
    shift
    echo "== $name: $* ($(date +%H:%M:%S))"
    # Only grep's "no line matched" is ignored; the command's own failure is recorded in its log and fails the run.
    "$@" 2>&1 | tee "$results/$name.log" | { grep -E '^\[ (BOOT|MEM ) \]|^Full BERT|^Evaluation of|^Generation of|^Test split|^Perplexity|agreement|after the prompt|PASSED|FAILED|FAIL' || true; } || status=$?
    if (( status )); then
        echo "[ EXIT ] $name exited with status $status" | tee -a "$results/$name.log"
        failed+=("$name")
    fi
}

for name in "${experiments[@]}"; do
    case $name in
        test) run test build/bench_bootstrap complex xw ;;
        primitives) run primitives build/bench_ops ;;
        bootstrap)
            run bootstrap build/bench_bootstrap
            run bootstrap-babies64 build/bench_bootstrap babies 64 complex xw
            run bootstrap-llama build/bench_bootstrap llama complex xw
            run bootstrap-n256 build/bench_bootstrap n256 complex xw ;;
        tiling) run tiling build/bench_tiling ;;
        bert) if needs $bert_base model.safetensors "bench/prepare_bert.sh base"; then run bert build/bench_bert; fi ;;
        breakdown) if needs $bert_base model.safetensors "bench/prepare_bert.sh base"; then run breakdown build/bench_bert breakdown; fi ;;
        scale31) if needs $bert_base model.safetensors "bench/prepare_bert.sh base"; then run scale31 build/bench_bert scale 31 unsanitized; fi ;;
        accuracy) if needs $bert_base model.safetensors "bench/prepare_bert.sh base"; then run accuracy build/bench_bert split; fi ;;
        bert-large) if needs $bert_large model.safetensors "bench/prepare_bert.sh large"; then run bert-large build/bench_bert large; fi ;;
        bert-n256) if needs $bert_base model.safetensors "bench/prepare_bert.sh base"; then run bert-n256 build/bench_bert n256; fi ;;
        bert-large-n256) if needs $bert_large model.safetensors "bench/prepare_bert.sh large"; then run bert-large-n256 build/bench_bert large n256; fi ;;
        llama) if needs $llama layer31.safetensors bench/prepare_llama.sh; then run llama build/bench_llama; fi ;;
        llama-sanitize) if needs $llama layer31.safetensors bench/prepare_llama.sh; then run llama-sanitize build/bench_llama sanitize; fi ;;
        generate) if needs $llama layer31.safetensors bench/prepare_llama.sh; then run generate build/bench_llama generate "$tokens"; fi ;;
        traffic)
            ncu=$(command -v ncu || echo /usr/local/cuda/bin/ncu)
            if [ -x "$ncu" ]; then
                run traffic "$ncu" --replay-mode app-range --cache-control all --print-units base --csv \
                    --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct \
                    build/bench_ops
            else
                echo "== traffic: skipped (Nsight Compute's ncu is not installed)"
            fi ;;
        *) echo "unknown experiment: $name" >&2; exit 1 ;;
    esac
    # Kept current, so an interrupted run keeps its tables; a failing report.py keeps the previous one and the run goes on.
    if python3 artifact/report.py "$results" > "$results/report.md.new"; then
        mv "$results/report.md.new" "$results/report.md"
    else
        rm -f "$results/report.md.new"
        echo "report.py failed; $results/report.md keeps the previous tables" >&2
    fi
done
echo
cat "$results/report.md" 2> /dev/null || echo "no report.md: report.py failed on every experiment" >&2
# The SHA-256 of this run's outputs, printed last so that a recording of the run ends with them.
(cd "$results" && sha256sum gpu.txt $(ls report.md 2> /dev/null) ./*.log > SHA256SUMS && echo &&
 echo "SHA-256 of $results:" && cat SHA256SUMS)
for prepare in "${!skipped[@]}"; do
    echo "SKIPPED, no model data (run $prepare):${skipped[$prepare]}" >&2
done
if (( ${#failed[@]} )); then
    echo "FAILED: ${failed[*]} (see their logs in $results)" >&2
fi
(( ${#failed[@]} + ${#skipped[@]} == 0 )) || exit 1
