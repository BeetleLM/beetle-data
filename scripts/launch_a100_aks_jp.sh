#!/usr/bin/env bash
# =============================================================================
# launch_a100_aks_jp.sh — Sequential 1×A100 launcher for the
#                        Arabic / Korean / Japanese / English run.
#
# What it does (in order):
#   0. Preflight: HF_TOKEN, repos, deps, disk, RAM, cores.
#   1. Start RAM watchdog in the background (kills launcher on RAM blow-up).
#   2. Train ko-ja bilingual tokenizer  (skip if already on HF).
#   3. Train ar-ko-en-ja multilingual tokenizer, 5M-line subsample,
#      vocab=96K (skip if already on HF).
#   4. Run 8 streaming pretokenization passes, sequentially, with the
#      RAM watchdog supervising each. Each pass produces a 2.5B-token
#      Beetle-Data dataset repo and is resumable on restart.
#
# Targets (one parquet repo per pass):
#   ar via ar-en  → Beetle-Data/ar-2_5B-ar-en
#   ko via ko-en  → Beetle-Data/ko-2_5B-ko-en
#   ko via ko-ja  → Beetle-Data/ko-2_5B-ko-ja
#   ja via ko-ja  → Beetle-Data/ja-2_5B-ko-ja
#   ar via multi  → Beetle-Data/ar-2_5B-multi
#   ko via multi  → Beetle-Data/ko-2_5B-multi
#   ja via multi  → Beetle-Data/ja-2_5B-multi
#   en via multi  → Beetle-Data/en-2_5B-multi
#
# (The bilingual English sides — en-for-ar-28B and en-for-ko-28B — already
# exist on Hugging Face with 12B tokens each, so we don't redo them here.)
#
# Safety guarantees:
#   - One step at a time. Never trains and pretokenizes concurrently.
#   - Background RAM watchdog SIGTERMs us if used RAM ≥ RAM_ABORT_GB.
#   - `set -euo pipefail` plus per-pass exit code check; first failure halts.
#   - Each pretok pass keeps a JSON checkpoint so re-launching after a kill
#     resumes from the last committed parquet shard.
#   - Pre-existing tokenizers/datasets are detected and skipped.
#
# Usage:
#   HF_TOKEN=hf_... scripts/launch_a100_aks_jp.sh
#
# Tunable env vars (sensible defaults below):
#   HF_USER             org/user for outputs (default: Beetle-Data)
#   TARGET_TOKENS       per-pass target (default: 2_500_000_000)
#   NUM_WORKERS         parallel tokenize workers (default: 12)
#   MULTI_VOCAB         multilingual vocab size  (default: 96000)
#   MULTI_SENTENCES     multilingual training lines (default: 5_000_000)
#   KOJA_VOCAB          ko-ja vocab size (default: 50000)
#   KOJA_SENTENCES      ko-ja training lines (default: 2_000_000)
#   RAM_ABORT_GB        watchdog abort threshold (default: 110)
#   RAM_WARN_GB         watchdog warn threshold (default: 95)
#   WORK_DIR            local staging root (default: ./pretok_streaming)
#   LOG_DIR             log root (default: ./logs/aks_jp)
#   SKIP_TRAIN          1 = skip both trainings (default: 0)
#   SKIP_PRETOK         1 = skip all pretok passes (default: 0)
# =============================================================================

set -euo pipefail

# ── Config ──────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BEETLE_DATA="$(cd "$SCRIPT_DIR/.." && pwd)"

HF_USER="${HF_USER:-Beetle-Data}"
TARGET_TOKENS="${TARGET_TOKENS:-2500000000}"
NUM_WORKERS="${NUM_WORKERS:-12}"
MULTI_VOCAB="${MULTI_VOCAB:-96000}"
MULTI_SENTENCES="${MULTI_SENTENCES:-5000000}"
KOJA_VOCAB="${KOJA_VOCAB:-50000}"
KOJA_SENTENCES="${KOJA_SENTENCES:-2000000}"
RAM_ABORT_GB="${RAM_ABORT_GB:-110}"
RAM_WARN_GB="${RAM_WARN_GB:-95}"
WORK_DIR="${WORK_DIR:-${BEETLE_DATA}/pretok_streaming}"
LOG_DIR="${LOG_DIR:-${BEETLE_DATA}/logs/aks_jp}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_PRETOK="${SKIP_PRETOK:-0}"

mkdir -p "$LOG_DIR" "$WORK_DIR"

# `python -m pipeline.X` requires cwd to be the package parent and the
# tokenizer training scripts write `tokenizer-*-local/` next to the cwd.
cd "$BEETLE_DATA"

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
log() { echo "[$(ts)] $*" | tee -a "$LOG_DIR/launch.log"; }

# ── HF_TOKEN sanity ─────────────────────────────────────────────────────────
if [[ -z "${HF_TOKEN:-}" ]]; then
    log "ERROR: HF_TOKEN must be set in the environment."
    exit 4
fi
export HF_TOKEN
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

# ── 0. Preflight ────────────────────────────────────────────────────────────
log "Step 0: preflight"
python3 "$SCRIPT_DIR/preflight_a100.py" --work-dir "$WORK_DIR" \
    2>&1 | tee -a "$LOG_DIR/preflight.log"

# ── 1. Background RAM watchdog ──────────────────────────────────────────────
log "Step 1: starting RAM watchdog (abort=${RAM_ABORT_GB} GB, warn=${RAM_WARN_GB} GB)"
"$SCRIPT_DIR/ram_monitor.sh" "$$" "$LOG_DIR/ram.log" \
    "$RAM_ABORT_GB" "$RAM_WARN_GB" 30 &
RAM_MON_PID=$!
trap 'log "trap: cleaning up RAM monitor (pid=$RAM_MON_PID)"; kill "$RAM_MON_PID" 2>/dev/null || true' EXIT

# ── HF helpers (bash) ───────────────────────────────────────────────────────
hf_repo_exists() {
    local kind="$1"  # model | dataset
    local repo="$2"
    local code
    code=$(
        curl -s -o /dev/null -w "%{http_code}" \
            -H "Authorization: Bearer ${HF_TOKEN}" \
            "https://huggingface.co/api/${kind}s/${repo}"
    )
    [[ "$code" == "200" ]]
}

hf_dataset_finalized() {
    local repo="$1"
    local code
    code=$(
        curl -s -o /dev/null -w "%{http_code}" \
            -H "Authorization: Bearer ${HF_TOKEN}" \
            "https://huggingface.co/datasets/${repo}/resolve/main/data/_finalized.json"
    )
    [[ "$code" == "200" ]]
}

# ── 2. Train ko-ja tokenizer ────────────────────────────────────────────────
KOJA_REPO="${HF_USER}/tokenizer-ko-ja"
MULTI_REPO="${HF_USER}/tokenizer-en-ar-ja-ko-multi"

if [[ "$SKIP_TRAIN" != "1" ]]; then
    log "Step 2: train ko-ja tokenizer  → ${KOJA_REPO}"
    if hf_repo_exists "model" "$KOJA_REPO"; then
        log "  ko-ja tokenizer already on HF; skipping."
    else
        python3 -u "$BEETLE_DATA/tok/ko-ja-tok.py" \
            --hf-user "$HF_USER" \
            --vocab-size "$KOJA_VOCAB" \
            --sentences "$KOJA_SENTENCES" \
            2>&1 | tee "$LOG_DIR/train_koja.log"
    fi

    # ── 3. Train multilingual tokenizer ─────────────────────────────────────
    log "Step 3: train multilingual tokenizer (5M lines, vocab=${MULTI_VOCAB})  → ${MULTI_REPO}"
    if hf_repo_exists "model" "$MULTI_REPO"; then
        log "  multilingual tokenizer already on HF; skipping."
    else
        python3 -u "$BEETLE_DATA/tok/multi-en-ar-ja-ko-tok.py" \
            --hf-user "$HF_USER" \
            --vocab-size "$MULTI_VOCAB" \
            --sentences "$MULTI_SENTENCES" \
            2>&1 | tee "$LOG_DIR/train_multi.log"
    fi
else
    log "SKIP_TRAIN=1 → skipping tokenizer training."
fi

# ── 4. Pretokenization passes (sequential) ──────────────────────────────────
# Format per row: src_repo|tokenizer_repo|dst_repo|label
PASSES=(
    "${HF_USER}/ar-raw-28B|${HF_USER}/tokenizer-ar-en|${HF_USER}/ar-2_5B-ar-en|ar_aren"
    "${HF_USER}/ko-raw-28B|${HF_USER}/tokenizer-ko-en|${HF_USER}/ko-2_5B-ko-en|ko_koen"
    "${HF_USER}/ko-raw-28B|${KOJA_REPO}|${HF_USER}/ko-2_5B-ko-ja|ko_koja"
    "${HF_USER}/ja-raw-28B|${KOJA_REPO}|${HF_USER}/ja-2_5B-ko-ja|ja_koja"
    "${HF_USER}/ar-raw-28B|${MULTI_REPO}|${HF_USER}/ar-2_5B-multi|ar_multi"
    "${HF_USER}/ko-raw-28B|${MULTI_REPO}|${HF_USER}/ko-2_5B-multi|ko_multi"
    "${HF_USER}/ja-raw-28B|${MULTI_REPO}|${HF_USER}/ja-2_5B-multi|ja_multi"
    "${HF_USER}/en-raw-28B|${MULTI_REPO}|${HF_USER}/en-2_5B-multi|en_multi"
)

if [[ "$SKIP_PRETOK" != "1" ]]; then
    log "Step 4: starting ${#PASSES[@]} pretokenization passes (TARGET_TOKENS=${TARGET_TOKENS})"
    pass_idx=0
    for entry in "${PASSES[@]}"; do
        IFS='|' read -r src tok dst label <<< "$entry"
        pass_idx=$((pass_idx + 1))

        log "  Pass ${pass_idx}/${#PASSES[@]} [${label}]: ${src}  +  ${tok}  →  ${dst}"

        if hf_dataset_finalized "$dst"; then
            log "    Already finalized on HF (data/_finalized.json present); skipping."
            continue
        fi

        python3 -u -m pipeline.pretokenize_streaming \
            --src-repo "$src" \
            --tokenizer-repo "$tok" \
            --dst-repo "$dst" \
            --target-tokens "$TARGET_TOKENS" \
            --num-workers "$NUM_WORKERS" \
            --local-dir "$WORK_DIR/$label" \
            2>&1 | tee "$LOG_DIR/pretok_${label}.log"
    done
else
    log "SKIP_PRETOK=1 → skipping pretokenization."
fi

log "ALL DONE. Logs in ${LOG_DIR}."
