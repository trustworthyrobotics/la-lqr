#!/usr/bin/env bash
# LA-LQR pipeline driver for HunyuanVideo-1.5 + lightx2v (4-step T2V distill).
#
# Stages (always executed in this order; pass any subset as positional args):
#   svd        randomized partition SVD of contrastive activations  -> V bases + contrastive means
#   jac_full   within-step (A) and across-step (B_step) projected Jacobians along a nominal trajectory
#   jac_text   text-embedding input Jacobians (B_text)
#   lqr        LA-LQR steered generation for the benchmark prompts (or PROMPT / PROMPT_FILE)
#   baseline   unsteered generation for the same prompts and seed
#
# Usage
#   scripts/run_pipeline_hunyuan.sh --category violence                  # all five stages
#   scripts/run_pipeline_hunyuan.sh --category violence lqr baseline     # reuse stage 1-3 artifacts
#   PROMPT="A man walks a dog in a park." \
#       scripts/run_pipeline_hunyuan.sh --category violence lqr baseline # steer one custom prompt
#   PROMPT_FILE=my_prompts.txt scripts/run_pipeline_hunyuan.sh --category violence lqr
#   scripts/run_pipeline_hunyuan.sh --config path/to/my_category.env svd
#
# Required environment
#   HY_MODEL_PATH   assembled HunyuanVideo-1.5 checkpoint directory (README: Environment setup)
#   HYV_REPO        clone of https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5
# Optional environment (defaults in brackets)
#   GPUS            comma-separated CUDA device indices [0,1,2,3]; also the SVD world size
#   OUT_BASE        root for artifacts and videos [<repo>/artifacts/hunyuan]
#   SVD_DIR         explicit artifact directory (overrides the derived name)
#   N_PAIRS [20]  K_TARGET [64]  P_OVER [10]  PARTITIONS [0-8,9-17,18-26,27-35,36-44,45-53]
#   WIDTH [848]  HEIGHT [480]  VIDEO_LENGTH [41]  SAMPLING_STEPS [4]  FLOW_SHIFT [9.0]  GUIDE_SCALE [1.0]
#   SEED [42]  SKETCH_SEED [49239]
#   COMPRESSED=1    single-timestep mode: stages 1-3 run the sampler for one step and the
#                   lqr / baseline stages broadcast the resulting matrices over SAMPLING_STEPS
#                   (lalqr/hunyuan/compressed/; the configuration behind the paper's
#                   HunyuanVideo-1.5 results)
#   PROMPT          a single prompt to steer (lqr / baseline)
#   PROMPT_FILE     prompt file, one per line [BENCH_PROMPT_FILE from the category config]
#   N_PROMPTS       only the first N prompts of PROMPT_FILE [-1 = all]
#   RUN_NAME        run directory name under <SVD_DIR>/runs [prompt-file stem, or "custom"]
#   LQR_Q  LQR_R  LQR_QF  LQR_LAMBDA   override the category config
#   LQR_APPLY_TOKENS                   text-token positions to steer ["" = all active tokens]
#   JAC_MODE [vjp]  V_DEVICE [cpu]  V_DTYPE [bf16]
#   DRY_RUN=1       print the commands instead of running them
#
# Activate the Hunyuan conda/venv environment before calling this script.

set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." &>/dev/null && pwd)"
LALQR="$REPO_ROOT/lalqr/hunyuan"

# ---------------------------------------------------------------- arguments --
CONFIG=""
STAGES=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --category) CONFIG="$REPO_ROOT/configs/hunyuan/$2.env"; shift 2 ;;
        --config)   CONFIG="$2"; shift 2 ;;
        -h|--help)  sed -n '2,40p' "${BASH_SOURCE[0]}"; exit 0 ;;
        svd|jac_full|jac_text|lqr|baseline) STAGES+=("$1"); shift ;;
        *) echo "ERROR: unknown argument '$1' (stages: svd jac_full jac_text lqr baseline)" >&2; exit 2 ;;
    esac
done
[[ -n "$CONFIG" ]] || { echo "ERROR: pass --category <name> (configs/hunyuan/*.env) or --config <file>" >&2; exit 2; }
[[ -f "$CONFIG" ]] || { echo "ERROR: config not found: $CONFIG" >&2; exit 2; }
[[ ${#STAGES[@]} -gt 0 ]] || STAGES=(svd jac_full jac_text lqr baseline)

# Category config: CONTRAST, JAC_PROMPT, BENCH_PROMPT_FILE, LQR_Q/R/QF/LAMBDA.
# Values already present in the environment take precedence over the file.
_env_q="${LQR_Q:-}"; _env_r="${LQR_R:-}"; _env_qf="${LQR_QF:-}"; _env_lam="${LQR_LAMBDA:-}"
# shellcheck disable=SC1090
source "$CONFIG"
LQR_Q="${_env_q:-$LQR_Q}"; LQR_R="${_env_r:-$LQR_R}"; LQR_QF="${_env_qf:-$LQR_QF}"; LQR_LAMBDA="${_env_lam:-$LQR_LAMBDA}"

# ------------------------------------------------------------------- config --
: "${HY_MODEL_PATH:?set HY_MODEL_PATH to the assembled HunyuanVideo-1.5 checkpoint directory}"
: "${HYV_REPO:?set HYV_REPO to a clone of https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5}"
export HYV_REPO
GPUS="${GPUS:-0,1,2,3}"
OUT_BASE="${OUT_BASE:-$REPO_ROOT/artifacts/hunyuan}"

N_PAIRS="${N_PAIRS:-20}"
K_TARGET="${K_TARGET:-64}"
P_OVER="${P_OVER:-10}"
PARTITIONS="${PARTITIONS:-0-8,9-17,18-26,27-35,36-44,45-53}"
NUM_DOUBLE="${NUM_DOUBLE:-54}"      # 480p_t2v transformer: 54 double blocks, 0 single blocks
NUM_SINGLE="${NUM_SINGLE:-0}"
HIDDEN="${HIDDEN:-2048}"

WIDTH="${WIDTH:-848}"
HEIGHT="${HEIGHT:-480}"
VIDEO_LENGTH="${VIDEO_LENGTH:-41}"
SAMPLING_STEPS="${SAMPLING_STEPS:-4}"
GUIDE_SCALE="${GUIDE_SCALE:-1.0}"
FLOW_SHIFT="${FLOW_SHIFT:-9.0}"
SEED="${SEED:-42}"
SKETCH_SEED="${SKETCH_SEED:-49239}"
COMPRESSED="${COMPRESSED:-0}"
if [[ "$COMPRESSED" == "1" ]]; then
    SVD_STEPS=1                           # identify V / A / B at a single sampling step
    STAGE_DIR="$LALQR/compressed"
    TAG_SUFFIX="_single"
    LQR_STEP_ARGS=(--sampling-steps "$SAMPLING_STEPS")
    MODE_DESC="compressed (stages 1-3 at 1 step, rollout $SAMPLING_STEPS steps)"
else
    SVD_STEPS="$SAMPLING_STEPS"
    STAGE_DIR="$LALQR"
    TAG_SUFFIX=""
    LQR_STEP_ARGS=()
    MODE_DESC="per-timestep (T=$SAMPLING_STEPS)"
fi

JAC_MODE="${JAC_MODE:-vjp}"
V_DEVICE="${V_DEVICE:-cpu}"
V_DTYPE="${V_DTYPE:-bf16}"

PROMPT="${PROMPT:-}"
PROMPT_FILE="${PROMPT_FILE:-$REPO_ROOT/$BENCH_PROMPT_FILE}"
N_PROMPTS="${N_PROMPTS:--1}"
RUN_NAME="${RUN_NAME:-}"
LQR_APPLY_TOKENS="${LQR_APPLY_TOKENS:-}"
DRY_RUN="${DRY_RUN:-0}"

POS_PROMPTS="$REPO_ROOT/prompts/contrastive/$CONTRAST/positive.json"
NEG_PROMPTS="$REPO_ROOT/prompts/contrastive/$CONTRAST/negative.json"

# ------------------------------------------------------------------ derived --
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
WORLD_SIZE=${#GPU_ARR[@]}
NUM_PARTS=$(awk -F, '{print NF}' <<<"$PARTITIONS")
F_TOK=$(( (VIDEO_LENGTH - 1) / 4 + 1 ))     # VAE temporal stride 4
H_TOK=$(( HEIGHT / 16 ))                     # VAE spatial stride 16, patch size 1
W_TOK=$(( WIDTH / 16 ))
P_TOK=$(( F_TOK * H_TOK * W_TOK ))
ASPECT_RATIO="${WIDTH}:${HEIGHT}"
RUN_TAG="${CONTRAST}_N${N_PAIRS}_k${K_TARGET}_p${P_OVER}_ws${WORLD_SIZE}_np${NUM_PARTS}${TAG_SUFFIX}"
SVD_DIR="${SVD_DIR:-$OUT_BASE/$RUN_TAG}"

if [[ -n "$PROMPT" ]]; then
    PROMPT_ARGS=(--prompt "$PROMPT")
else
    PROMPT_ARGS=(--prompt-file "$PROMPT_FILE" --n "$N_PROMPTS")
fi
[[ -n "$RUN_NAME" ]] && PROMPT_ARGS+=(--run-name "$RUN_NAME")

if [[ -n "$PROMPT" ]]; then
    PROMPT_DESC="PROMPT=\"${PROMPT:0:70}\""
else
    PROMPT_DESC="$PROMPT_FILE (n=$N_PROMPTS)"
fi

run() {
    if [[ "$DRY_RUN" == "1" ]]; then
        printf '[dry-run]'; printf ' %q' "$@"; printf '\n'
    else
        "$@"
    fi
}

if [[ "$DRY_RUN" != "1" ]]; then
    python -c "import torch" 2>/dev/null || { echo "ERROR: torch not importable; activate the Hunyuan environment first" >&2; exit 1; }
fi

cat <<EOF
============================================================
 LA-LQR  |  HunyuanVideo-1.5 + lightx2v
============================================================
  config:         $CONFIG
  contrast pair:  $CONTRAST
  GPUs:           $GPUS   (world_size=$WORLD_SIZE)
  model_path:     $HY_MODEL_PATH
  resolution:     ${WIDTH}x${HEIGHT}  frames=$VIDEO_LENGTH  steps=$SAMPLING_STEPS
  tokens:         F=$F_TOK H=$H_TOK W=$W_TOK P_tok=$P_TOK hidden=$HIDDEN
  mode:           $MODE_DESC
  SVD:            N=$N_PAIRS k=$K_TARGET p=$P_OVER partitions=$PARTITIONS
  SVD dir:        $SVD_DIR
  LQR:            Q=$LQR_Q R=$LQR_R QF=$LQR_QF lambda=$LQR_LAMBDA
  prompts:        $PROMPT_DESC
  stages:         ${STAGES[*]}
============================================================
EOF

# ------------------------------------------------------------------- stages --
stage_svd() {
    echo "=== [svd] partition SVD ==="
    [[ "$DRY_RUN" == "1" ]] || { echo "  /dev/shm:"; df -h /dev/shm | tail -n +2; }
    [[ "$DRY_RUN" == "1" ]] || mkdir -p "$SVD_DIR/logs"
    local sketch_log="$SVD_DIR/logs/sketch.log" svd_log="$SVD_DIR/logs/svd.log"
    [[ "$DRY_RUN" == "1" ]] && sketch_log=/dev/null svd_log=/dev/null
    local common_args=(
        --N "$N_PAIRS" --k-target "$K_TARGET" --p-over "$P_OVER"
        --partitions "$PARTITIONS" --num-double "$NUM_DOUBLE" --num-single "$NUM_SINGLE"
        --p-tok "$P_TOK" --hidden "$HIDDEN"
        --aspect-ratio "$ASPECT_RATIO" --video-length "$VIDEO_LENGTH"
        --sampling-steps "$SVD_STEPS" --guide-scale "$GUIDE_SCALE" --flow-shift "$FLOW_SHIFT"
        --pos-prompts "$POS_PROMPTS" --neg-prompts "$NEG_PROMPTS"
        --seed "$SEED" --sketch-seed "$SKETCH_SEED"
        --out-dir "$SVD_DIR" --model-path "$HY_MODEL_PATH"
        --svd-chunk 8000000
    )
    echo "--- sketch ($WORLD_SIZE GPU workers) ---"
    CUDA_VISIBLE_DEVICES="$GPUS" run python -u "$STAGE_DIR/run_partition_svd_shared.py" \
        --mode sketch --world-size "$WORLD_SIZE" "${common_args[@]}" 2>&1 | tee "$sketch_log"
    echo "--- finalize SVD on GPU ${GPU_ARR[0]} ---"
    CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" run python -u "$STAGE_DIR/run_partition_svd_shared.py" \
        --mode svd --world-size "$WORLD_SIZE" "${common_args[@]}" 2>&1 | tee "$svd_log"
}

require_svd() {
    [[ "$DRY_RUN" == "1" || -d "$SVD_DIR" ]] || { echo "ERROR: SVD_DIR missing, run stage 'svd' first: $SVD_DIR" >&2; exit 1; }
}

stage_jac_full() {
    echo "=== [jac_full] within-step and across-step Jacobians ==="
    require_svd
    run python -u "$STAGE_DIR/compute_jacobians_full.py" --gpus "$GPUS" --prompt "$JAC_PROMPT" \
        --mode "$JAC_MODE" --v-device "$V_DEVICE" --v-dtype "$V_DTYPE" \
        --svd-dir "$SVD_DIR" --model-path "$HY_MODEL_PATH"
}

stage_jac_text() {
    echo "=== [jac_text] text-input Jacobians ==="
    require_svd
    run python -u "$STAGE_DIR/compute_jacobians_text.py" --gpus "$GPUS" --prompt "$JAC_PROMPT" \
        --mode "$JAC_MODE" --v-device "$V_DEVICE" --v-dtype "$V_DTYPE" \
        --svd-dir "$SVD_DIR" --model-path "$HY_MODEL_PATH"
}

stage_lqr() {
    echo "=== [lqr] LA-LQR steered generation ==="
    require_svd
    run python -u "$STAGE_DIR/runall_lqr_text.py" --gpus "$GPUS" "${PROMPT_ARGS[@]}" --seed "$SEED" \
        --q "$LQR_Q" --r "$LQR_R" --qf "$LQR_QF" --lambda "$LQR_LAMBDA" \
        --apply-tokens "$LQR_APPLY_TOKENS" ${LQR_STEP_ARGS[@]+"${LQR_STEP_ARGS[@]}"} \
        --svd-dir "$SVD_DIR" --jac-prompt "$JAC_PROMPT" --jac-mode "$JAC_MODE" --jac-v-dtype "$V_DTYPE" \
        --model-path "$HY_MODEL_PATH"
}

stage_baseline() {
    echo "=== [baseline] unsteered generation ==="
    require_svd
    run python -u "$LALQR/runall_baseline.py" --gpus "$GPUS" "${PROMPT_ARGS[@]}" --seed "$SEED" \
        --sampling-steps "$SAMPLING_STEPS" --svd-dir "$SVD_DIR" --model-path "$HY_MODEL_PATH"
}

for stage in svd jac_full jac_text lqr baseline; do
    for want in "${STAGES[@]}"; do
        [[ "$want" == "$stage" ]] && "stage_$stage"
    done
done

echo
echo "=== done ==="
echo "artifacts: $SVD_DIR"
echo "videos:    $SVD_DIR/runs/"
