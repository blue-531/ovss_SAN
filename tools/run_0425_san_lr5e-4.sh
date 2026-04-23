#!/bin/bash
# Extend LR sweep: add LR=5e-4 (between 3e-4 and 1e-3) on the same 8-subset
# used in Phase 1. Results land in the existing 0425_san_lr_sweep/lr_5e-4/
# so pick_optimal_lr.py can re-rank with 5 LRs.

set -u
cd "$(dirname "$0")/.."

CONDA_EXE="${CONDA_EXE:-/home/stk14570/anaconda3/bin/conda}"

OUT_BASE=output/0425_san_lr_sweep
MASTER_LOG=${OUT_BASE}_5e-4_append.log
mkdir -p "$OUT_BASE/lr_5e-4"

LR=5e-4
SEED=42
DATASETS=(pst900 paxray_bones paxray_lungs paxray_mediastinum kvasir_instrument cub_200 deepcrack atlantis)

CFG_COMMON=(
    --lora-rank 4 --lora-layers 4
    --lora-lr "$LR"
    --beta 0.1
    --preserve-weight 0.1 --preserve-target loser --preserve-confidence 0.8
    --conf-q 0.95
    --seed "$SEED"
)

declare -A VAL_OVERRIDE=(
    [atlantis]=atlantis_mess_test_subset200_sem_seg
    [cub_200]=cub_200_mess_test_subset400_sem_seg
)

# Queue split — balance by expected runtime (cub_200 slowest, keep it with atlantis).
QUEUE_0=(cub_200 pst900 paxray_bones paxray_lungs)
QUEUE_1=(atlantis deepcrack paxray_mediastinum kvasir_instrument)

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
log()   { echo "[$(stamp)] $*" | tee -a "$MASTER_LOG"; }

log "================================================================"
log "  LR sweep extension: LR=${LR} × 8 datasets × seed ${SEED}"
log "================================================================"

run_one() {
    local gpu=$1 ds=$2
    local val_arg=""
    if [ -n "${VAL_OVERRIDE[$ds]:-}" ]; then
        val_arg="--val-dataset ${VAL_OVERRIDE[$ds]}"
    fi
    local outdir="$OUT_BASE/lr_${LR}/${ds}"
    mkdir -p "$outdir"
    local logf="$outdir/run.log"
    log "GPU${gpu} START $ds"
    CUDA_VISIBLE_DEVICES=$gpu "$CONDA_EXE" run -n san python tools/few_shot_adapt_san_v11.py \
        --dataset "$ds" $val_arg \
        --n-shots 64 \
        "${CFG_COMMON[@]}" \
        --output-dir "$outdir" \
        > "$logf" 2>&1
    local rc=$?
    log "GPU${gpu} DONE  $ds  rc=$rc"
    return $rc
}

worker() {
    local gpu=$1; shift
    for ds in "$@"; do
        run_one "$gpu" "$ds" || log "GPU${gpu} WARN $ds failed"
    done
    log "GPU${gpu} queue empty"
}

worker 0 "${QUEUE_0[@]}" & P0=$!
worker 1 "${QUEUE_1[@]}" & P1=$!
wait $P0; log "GPU0 rc=$?"
wait $P1; log "GPU1 rc=$?"

log "================================================================"
log "Re-analyze with all 5 LRs..."
log "================================================================"
"$CONDA_EXE" run -n san python tools/pick_optimal_lr.py \
    --dir "$OUT_BASE" \
    --lrs 1e-3 5e-4 3e-4 1e-4 5e-5 \
    --output /tmp/san_optimal_lr.txt \
    2>&1 | tee -a "$MASTER_LOG"

log "DONE"
