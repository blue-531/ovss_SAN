#!/bin/bash
# SAN v18 Phase A: v18-B canonical × 21 datasets × 3 seeds.
#
# Parallels CAT-Seg/tools/run_0425_v18_phase_a.sh — same scientific goal,
# SAN backbone. Differences from CAT-Seg Phase A:
#   * SAN flags: --lora-{rank,layers,lr} instead of --vision-lora-{...}.
#   * No --no-train-delta (SAN has no free δ — adapter-only is the text path).
#   * No --confusion-mode / --iou-method / --winner-iou-space
#     (SAN port hard-wires entropy_q quantile + full-res SAN output + box_local).
#   * Fast eval subsets via VAL_OVERRIDE, identical to run_0424_exp1_san.sh
#     so ΔFinal here is directly comparable to the v11 SAN baseline table.
#
# Config = v18-B:
#   - Vision LoRA on rec_head Q/V, last 4 blocks, r=4
#   - Text orthogonal adapter r=4, α_init=0.01
#   - Class-weighted DPO reward γ=1.0
#   - Pseudo-source = winner
#   - Lovász preservation on outside-box, target=loser, τ=0.8
#
# Eval: --eval-interval 1000 → only baseline (shot 0) + final shot recorded.
# ΔFinal analysis = results[-1].val_miou − results[0].val_miou per run.
#
# 21 datasets × 3 seeds = 63 runs. SAN is roughly 2-3× faster per shot than
# CAT-Seg (no sliding-window eval), estimated ~2-3h wall on 2 GPUs.

set -u
cd "$(dirname "$0")/.."
CONDA_EXE="${CONDA_EXE:-/home/stk14570/anaconda3/bin/conda}"

OUT_BASE=output/0425_san_v18_phase_a
MASTER_LOG=${OUT_BASE}_master.log
mkdir -p "$OUT_BASE"

DATASETS=(
    atlantis bdd100k chase_db1 corrosion_cs cub_200 cwfid deepcrack
    floodnet foodseg isaid kvasir_instrument mhp_v1
    paxray_bones paxray_diaphragm paxray_lungs paxray_mediastinum
    pst900 suim uavid worldfloods zerowaste
)

SEEDS=(42 123 456)

# Mirror of run_0424_exp1_san.sh VAL_OVERRIDE for apples-to-apples vs v11 SAN.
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

CFG=(
    --lora-rank 4 --lora-layers 4 --lora-lr 1e-3
    --beta 0.1
    --preserve-weight 0.1 --preserve-target loser --preserve-confidence 0.8
    --preserve-loss lovasz
    --conf-q 0.95
    --reward-mode class_weighted --reward-gamma 1.0
    --text-lora-rank 4 --text-lora-lr 1e-3 --text-lora-alpha-init 0.01
    --pseudo-source winner
    --eval-interval 1000
)

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
log()   { echo "[$(stamp)] $*" | tee -a "$MASTER_LOG"; }

# Build queue, skipping existing results.
QFILE="$OUT_BASE/queue.tsv"
: > "$QFILE"
for seed in "${SEEDS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        outdir="$OUT_BASE/seed${seed}/${ds}"
        if compgen -G "$outdir/san_v18_*.json" > /dev/null; then
            continue
        fi
        printf '%s\t%s\n' "$seed" "$ds" >> "$QFILE"
    done
done

n_total=$(wc -l < "$QFILE")
log "================================================================"
log "  SAN v18 Phase A: v18-B × 21 datasets × ${#SEEDS[@]} seeds"
log "  Remaining after skip-existing: ${n_total} runs"
log "================================================================"

awk 'NR%2==1' "$QFILE" > "${QFILE}.g0"
awk 'NR%2==0' "$QFILE" > "${QFILE}.g1"

run_one() {
    local gpu=$1 seed=$2 ds=$3
    local nshots=${NSHOTS_OVERRIDE[$ds]:-64}
    local val_arg=""
    if [ -n "${VAL_OVERRIDE[$ds]:-}" ]; then
        val_arg="--val-dataset ${VAL_OVERRIDE[$ds]}"
    fi
    local outdir="$OUT_BASE/seed${seed}/${ds}"
    mkdir -p "$outdir"
    local logf="$outdir/run.log"

    log "GPU${gpu} START seed${seed}/${ds}  nshots=${nshots}"
    CUDA_VISIBLE_DEVICES=$gpu "$CONDA_EXE" run -n san python tools/few_shot_adapt_san_v18.py \
        --dataset "$ds" $val_arg \
        --n-shots "$nshots" --seed "$seed" \
        "${CFG[@]}" \
        --output-dir "$outdir" \
        > "$logf" 2>&1
    local rc=$?
    log "GPU${gpu} DONE  seed${seed}/${ds}  rc=${rc}"
    return $rc
}

worker() {
    local gpu=$1 qfile=$2
    while IFS=$'\t' read -r seed ds; do
        [ -z "$seed" ] && continue
        run_one "$gpu" "$seed" "$ds" \
            || log "GPU${gpu} WARN seed${seed}/${ds} failed"
    done < "$qfile"
    log "GPU${gpu} queue empty"
}

worker 0 "${QFILE}.g0" & P0=$!
worker 1 "${QFILE}.g1" & P1=$!

wait $P0; log "GPU0 rc=$?"
wait $P1; log "GPU1 rc=$?"

log "================================================================"
log "  Phase A DONE — $OUT_BASE/seed*/*/san_v18_*.json"
log "================================================================"
