#!/bin/bash
# SAN LR sweep + full-eval validation + seed variance.
#
# Phase 1: LR sweep
#   4 LRs × 8 datasets × seed 42 = 32 runs, subset-eval.
# Phase 2: optimal-LR rerun on full val
#   {atlantis, cub_200} × optimal-LR × seed 42 = 2 runs.
#   (Only atlantis and cub_200 use eval subsets in the LR sweep.)
# Phase 3: seed variance at optimal LR
#   8 datasets × 2 extra seeds (43, 44) × optimal-LR = 16 runs.

set -u
cd "$(dirname "$0")/.."

CONDA_EXE="${CONDA_EXE:-/home/stk14570/anaconda3/bin/conda}"

OUT_BASE=output/0425_san_lr_sweep
MASTER_LOG=${OUT_BASE}_master.log
mkdir -p "$OUT_BASE"

LRS=(1e-3 3e-4 1e-4 5e-5)
DATASETS=(pst900 paxray_bones paxray_lungs paxray_mediastinum kvasir_instrument cub_200 deepcrack atlantis)

CFG_COMMON=(
    --lora-rank 4
    --lora-layers 4
    --beta 0.1
    --preserve-weight 0.1
    --preserve-target loser
    --preserve-confidence 0.8
    --conf-q 0.95
)

declare -A VAL_OVERRIDE=(
    [atlantis]=atlantis_mess_test_subset200_sem_seg
    [cub_200]=cub_200_mess_test_subset400_sem_seg
)

declare -A NSHOTS_OVERRIDE=(
    [chase_db1]=8
    [cwfid]=32
)

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
log()   { echo "[$(stamp)] $*" | tee -a "$MASTER_LOG"; }

# ----- single-run invocation ------------------------------------------------
run_one() {
    local gpu=$1 lr=$2 ds=$3 seed=$4 outdir=$5 val_arg_override=${6:-}

    local nshots=${NSHOTS_OVERRIDE[$ds]:-64}
    local val_arg=""
    if [ -n "$val_arg_override" ]; then
        val_arg="--val-dataset $val_arg_override"
    elif [ -n "${VAL_OVERRIDE[$ds]:-}" ]; then
        val_arg="--val-dataset ${VAL_OVERRIDE[$ds]}"
    fi

    mkdir -p "$outdir"
    local logf="$outdir/run.log"
    log "GPU${gpu} START ${lr}/${ds} seed=${seed}${val_arg_override:+ (full-val)}"
    CUDA_VISIBLE_DEVICES=$gpu "$CONDA_EXE" run -n san python tools/few_shot_adapt_san_v11.py \
        --dataset "$ds" $val_arg \
        --n-shots $nshots \
        --lora-lr "$lr" \
        --seed "$seed" \
        "${CFG_COMMON[@]}" \
        --output-dir "$outdir" \
        > "$logf" 2>&1
    local rc=$?
    log "GPU${gpu} DONE  ${lr}/${ds} seed=${seed} rc=$rc"
    return $rc
}

# Worker: consume a single-line queue from a file.
worker() {
    local gpu=$1 qfile=$2
    while IFS=$'\t' read -r lr ds seed outdir val_override; do
        [ -z "$lr" ] && continue
        run_one "$gpu" "$lr" "$ds" "$seed" "$outdir" "${val_override:-}" \
            || log "GPU${gpu} WARN ${lr}/${ds} seed=${seed} failed"
    done < "$qfile"
    log "GPU${gpu} queue ${qfile} empty"
}

# Split a queue file into 2 halves (GPU0 gets even lines, GPU1 gets odd).
split_queue() {
    local qfile=$1
    awk 'NR%2==1' "$qfile" > "${qfile}.g0"
    awk 'NR%2==0' "$qfile" > "${qfile}.g1"
}

# ─── Phase 1: LR sweep ──────────────────────────────────────────────────────
log "================================================================"
log "  Phase 1: LR sweep (4 LRs × 8 datasets × seed 42)"
log "================================================================"

QFILE_P1="${OUT_BASE}/queue_p1.tsv"
: > "$QFILE_P1"
for lr in "${LRS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        outdir="${OUT_BASE}/lr_${lr}/${ds}"
        printf '%s\t%s\t%s\t%s\t\n' "$lr" "$ds" 42 "$outdir" >> "$QFILE_P1"
    done
done
split_queue "$QFILE_P1"

worker 0 "${QFILE_P1}.g0" & P0=$!
worker 1 "${QFILE_P1}.g1" & P1=$!
wait $P0; log "Phase 1 GPU0 rc=$?"
wait $P1; log "Phase 1 GPU1 rc=$?"

# ─── Pick optimal LR ─────────────────────────────────────────────────────────
log "Analyzing Phase 1 and picking optimal LR..."
"$CONDA_EXE" run -n san python tools/pick_optimal_lr.py \
    --dir "$OUT_BASE" \
    --lrs "${LRS[@]}" \
    --output /tmp/san_optimal_lr.txt \
    2>&1 | tee -a "$MASTER_LOG"

OPTIMAL_LR=$(cat /tmp/san_optimal_lr.txt)
log "OPTIMAL LR: ${OPTIMAL_LR}"

# ─── Phase 2: full-val re-evaluation at optimal LR ──────────────────────────
log "================================================================"
log "  Phase 2: full-val re-evaluation at LR=${OPTIMAL_LR}"
log "================================================================"

QFILE_P2="${OUT_BASE}/queue_p2.tsv"
: > "$QFILE_P2"
# For atlantis and cub_200, use the non-subset val register name.
printf '%s\t%s\t%s\t%s\t%s\n' "$OPTIMAL_LR" "atlantis" 42 \
    "${OUT_BASE}/optimal_full/atlantis" "atlantis_mess_test_sem_seg" >> "$QFILE_P2"
printf '%s\t%s\t%s\t%s\t%s\n' "$OPTIMAL_LR" "cub_200" 42 \
    "${OUT_BASE}/optimal_full/cub_200" "cub_200_mess_test_sem_seg" >> "$QFILE_P2"
split_queue "$QFILE_P2"

worker 0 "${QFILE_P2}.g0" & P0=$!
worker 1 "${QFILE_P2}.g1" & P1=$!
wait $P0; log "Phase 2 GPU0 rc=$?"
wait $P1; log "Phase 2 GPU1 rc=$?"

# ─── Phase 3: seed variance at optimal LR ───────────────────────────────────
log "================================================================"
log "  Phase 3: seed variance at LR=${OPTIMAL_LR}  (seeds 43, 44)"
log "================================================================"

QFILE_P3="${OUT_BASE}/queue_p3.tsv"
: > "$QFILE_P3"
for seed in 43 44; do
    for ds in "${DATASETS[@]}"; do
        outdir="${OUT_BASE}/optimal_seed${seed}/${ds}"
        printf '%s\t%s\t%s\t%s\t\n' "$OPTIMAL_LR" "$ds" "$seed" "$outdir" >> "$QFILE_P3"
    done
done
split_queue "$QFILE_P3"

worker 0 "${QFILE_P3}.g0" & P0=$!
worker 1 "${QFILE_P3}.g1" & P1=$!
wait $P0; log "Phase 3 GPU0 rc=$?"
wait $P1; log "Phase 3 GPU1 rc=$?"

log "================================================================"
log "  ALL PHASES DONE"
log "================================================================"
