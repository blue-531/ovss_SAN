#!/bin/bash
# Fill in the 13 missing datasets at LR=3e-4 so we have a full 21-dataset
# run to plot alongside 1e-3 and 1e-4.

set -u
cd "$(dirname "$0")/.."
CONDA_EXE="${CONDA_EXE:-/home/stk14570/anaconda3/bin/conda}"

OUT_BASE=output/0425_san_v11_lr3e-4_full
PHASE1_DIR=output/0425_san_lr_sweep/lr_3e-4
MASTER_LOG=${OUT_BASE}_master.log
mkdir -p "$OUT_BASE"

SEED=42
LR=3e-4

CFG_COMMON=(
    --lora-rank 4 --lora-layers 4 --lora-lr "$LR"
    --beta 0.1
    --preserve-weight 0.1 --preserve-target loser --preserve-confidence 0.8
    --conf-q 0.95 --seed "$SEED"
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
declare -A NSHOTS_OVERRIDE=([chase_db1]=8 [cwfid]=32)

ALREADY=(pst900 paxray_bones paxray_lungs paxray_mediastinum kvasir_instrument cub_200 deepcrack atlantis)
REMAINING=(bdd100k chase_db1 corrosion_cs cwfid floodnet foodseg isaid mhp_v1 paxray_diaphragm suim uavid worldfloods zerowaste)

# longest-first queues
QUEUE_0=(foodseg isaid mhp_v1 uavid corrosion_cs cwfid paxray_diaphragm)
QUEUE_1=(bdd100k suim floodnet zerowaste worldfloods chase_db1)

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
log()   { echo "[$(stamp)] $*" | tee -a "$MASTER_LOG"; }

log "================================================================"
log "  Fill in 3e-4 full 21-ds (symlink ${#ALREADY[@]}, run ${#REMAINING[@]})"
log "================================================================"

for ds in "${ALREADY[@]}"; do
    src="$PHASE1_DIR/$ds"; dst="$OUT_BASE/$ds"
    if [ -d "$src" ] && [ ! -e "$dst" ]; then
        ln -s "$(readlink -f "$src")" "$dst"
        log "  linked: $ds"
    fi
done

run_one() {
    local gpu=$1 ds=$2
    local nshots=${NSHOTS_OVERRIDE[$ds]:-64}
    local val_arg=""
    [ -n "${VAL_OVERRIDE[$ds]:-}" ] && val_arg="--val-dataset ${VAL_OVERRIDE[$ds]}"
    local outdir="$OUT_BASE/$ds"
    mkdir -p "$outdir"
    log "GPU${gpu} START $ds"
    CUDA_VISIBLE_DEVICES=$gpu "$CONDA_EXE" run -n san python tools/few_shot_adapt_san_v11.py \
        --dataset "$ds" $val_arg --n-shots $nshots \
        "${CFG_COMMON[@]}" --output-dir "$outdir" \
        > "$outdir/run.log" 2>&1
    log "GPU${gpu} DONE  $ds  rc=$?"
}

worker() { local gpu=$1; shift; for ds in "$@"; do run_one "$gpu" "$ds"; done; log "GPU${gpu} empty"; }

worker 0 "${QUEUE_0[@]}" & P0=$!
worker 1 "${QUEUE_1[@]}" & P1=$!
wait $P0; wait $P1
log "DONE"
