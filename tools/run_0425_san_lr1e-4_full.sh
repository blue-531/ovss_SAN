#!/bin/bash
# Full 21-dataset SAN v11 at optimal LR=1e-4.
#
# Reuses Phase 1 runs for 8 already-done datasets (from 0425_san_lr_sweep/lr_1e-4/),
# runs the remaining 13 datasets.
#
# Output: SAN/output/0425_san_v11_lr1e-4_full/<ds>/

set -u
cd "$(dirname "$0")/.."

CONDA_EXE="${CONDA_EXE:-/home/stk14570/anaconda3/bin/conda}"

OUT_BASE=output/0425_san_v11_lr1e-4_full
MASTER_LOG=${OUT_BASE}_master.log
PHASE1_DIR=output/0425_san_lr_sweep/lr_1e-4
mkdir -p "$OUT_BASE"

SEED=42
LR=1e-4

CFG_COMMON=(
    --lora-rank 4
    --lora-layers 4
    --lora-lr "$LR"
    --beta 0.1
    --preserve-weight 0.1
    --preserve-target loser
    --preserve-confidence 0.8
    --conf-q 0.95
    --seed "$SEED"
)

declare -A VAL_OVERRIDE=(
    [atlantis]=atlantis_mess_test_subset200_sem_seg
    [bdd100k]=bdd100k_mess_val_subset200_sem_seg
    [floodnet]=floodnet_mess_test_subset200_sem_seg
    [foodseg]=foodseg_mess_test_subset400_sem_seg
    [isaid]=isaid_mess_val_subset200_sem_seg
    [mhp_v1]=mhp_v1_mess_test_subset200_sem_seg
    [uavid]=uavid_mess_val_subset200_sem_seg
    [zerowaste]=zerowaste_mess_test_subset200_sem_seg
    [cub_200]=cub_200_mess_test_subset400_sem_seg
)

declare -A NSHOTS_OVERRIDE=(
    [chase_db1]=8
    [cwfid]=32
)

# Already-done from Phase 1 lr_1e-4:
ALREADY_DONE=(pst900 paxray_bones paxray_lungs paxray_mediastinum kvasir_instrument cub_200 deepcrack atlantis)
# All 21 - 8 = 13 remaining:
QUEUE_0=(foodseg mhp_v1 bdd100k suim floodnet pst900_na)   # placeholder, real queue below
QUEUE_1=(isaid uavid corrosion_cs zerowaste cwfid deepcrack_na)

# Proper 13-remaining split:
REMAINING=(bdd100k chase_db1 corrosion_cs cwfid floodnet foodseg isaid mhp_v1 paxray_diaphragm suim uavid worldfloods zerowaste)
# Balance by expected runtime (largest first):
QUEUE_0=(foodseg isaid mhp_v1 uavid corrosion_cs cwfid paxray_diaphragm)
QUEUE_1=(bdd100k suim floodnet zerowaste worldfloods chase_db1)

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
log()   { echo "[$(stamp)] $*" | tee -a "$MASTER_LOG"; }

log "================================================================"
log "  Full 21-ds SAN v11 at LR=${LR} (optimal from 0425 sweep)"
log "  Reusing ${#ALREADY_DONE[@]} runs from Phase 1; running ${#REMAINING[@]} new."
log "================================================================"

# Step 1: symlink already-done runs into OUT_BASE.
for ds in "${ALREADY_DONE[@]}"; do
    src="$PHASE1_DIR/$ds"
    dst="$OUT_BASE/$ds"
    if [ -d "$src" ] && [ ! -e "$dst" ]; then
        ln -s "$(readlink -f "$src")" "$dst"
        log "  linked: $ds (from Phase 1)"
    fi
done

# Step 2: queue + worker for remaining datasets.
run_one() {
    local gpu=$1 ds=$2
    local nshots=${NSHOTS_OVERRIDE[$ds]:-64}
    local val_arg=""
    if [ -n "${VAL_OVERRIDE[$ds]:-}" ]; then
        val_arg="--val-dataset ${VAL_OVERRIDE[$ds]}"
    fi
    local outdir="$OUT_BASE/$ds"
    mkdir -p "$outdir"
    local logf="$outdir/run.log"
    log "GPU${gpu} START $ds  nshots=$nshots"
    CUDA_VISIBLE_DEVICES=$gpu "$CONDA_EXE" run -n san python tools/few_shot_adapt_san_v11.py \
        --dataset "$ds" $val_arg \
        --n-shots $nshots \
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
log "  DONE — 21 datasets available at $OUT_BASE/<ds>/"
log "================================================================"
