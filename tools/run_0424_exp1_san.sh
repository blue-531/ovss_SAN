#!/bin/bash
# Exp 1 on SAN — v11 L canonical (ViLD candidate source) on 21 MESS datasets.
#
# SAN adaptation runs much faster than CAT-Seg (no sliding-window eval; mask
# aggregation is cheaper than pixel cost-aggregation). Expect ~5-10 min per
# dataset, total ~1h on 2 GPUs.
#
# Note: MC-dropout variant intentionally skipped for SAN (per 2026-04-24
# decision). This run is ViLD-only to establish "does v11 generalize to
# another OVSS backbone".

set -u
cd "$(dirname "$0")/.."

CONDA_EXE="${CONDA_EXE:-/home/stk14570/anaconda3/bin/conda}"

OUT_BASE=output/0424_exp1_san_v11
MASTER_LOG=${OUT_BASE}_master.log
mkdir -p "$OUT_BASE"

SEED=42

CFG_COMMON=(
    --lora-rank 4
    --lora-layers 4
    --lora-lr 1e-3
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

# Queues — longest first.
QUEUE_0=(cub_200 atlantis isaid uavid corrosion_cs zerowaste deepcrack paxray_bones paxray_mediastinum cwfid)
QUEUE_1=(foodseg mhp_v1 bdd100k suim floodnet pst900 worldfloods paxray_diaphragm paxray_lungs kvasir_instrument chase_db1)

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
log()   { echo "[$(stamp)] $*" | tee -a "$MASTER_LOG"; }

log "================================================================"
log "  Exp 1 on SAN: v11 L canonical (ViLD K=14) × 21 MESS datasets"
log "================================================================"

run_one() {
    local gpu=$1 ds=$2
    local nshots=${NSHOTS_OVERRIDE[$ds]:-64}
    local val_arg=""
    if [ -n "${VAL_OVERRIDE[$ds]:-}" ]; then
        val_arg="--val-dataset ${VAL_OVERRIDE[$ds]}"
    fi

    local outdir="$OUT_BASE/${ds}"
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
    log "GPU${gpu} QUEUE EMPTY"
}

worker 0 "${QUEUE_0[@]}" & P0=$!
worker 1 "${QUEUE_1[@]}" & P1=$!

wait $P0; log "GPU0 rc=$?"
wait $P1; log "GPU1 rc=$?"

log "================================================================"
log "  ALL DONE — see $OUT_BASE/<ds>/san_v11_*.json"
log "================================================================"
