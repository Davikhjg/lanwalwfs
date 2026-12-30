#!/usr/bin/env bash
set -euo pipefail

REPO="Davikhjg/lanwalwfs"
WORKFLOW="03_run_hindcast_verify.yml"
RUN_HOURS="30"
MAX_CONCURRENT=4
DAILY_BUDGET=16
POLL_SECONDS=120
DISPATCH_GAP_SECONDS=65
LOG_FILE="$HOME/.wrf_hindcast_dispatch.log"
DRY_RUN=false

[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true
touch "$LOG_FILE"

# Lote 1 (imediato): 5 casos VCAN já existentes no dropdown
DATES=(
  "20260212_00"
  "20250110_00"
  "20240222_00"
  "20240210_12"
  "20240124_00"
  # --- Descomente abaixo para disparar a expansão multirregime 2021-2026 ---
  # "20211128_00"   # VCAN granizo Agreste
  # "20220221_00"   # VCAN temporal elétrico 40 mm/30 min Maceió
  # "20220519_00"   # Frente fria intensa SE/AL/PE
  # "20220524_12"   # DOL extremo final de maio/2022 (init 12Z anti spin-up)
  # "20220620_00"   # Frente oceânica + alísios (102 municípios)
  # "20220701_00"   # DOL enchente Mundaú (50 cidades em emergência)
  # "20221205_00"   # VCAN dezembro (45,8 mm em 1 dia)
  # "20231219_00"   # VCAN granizo/downburst Agreste + Litoral
  # "20230706_12"   # VCMN / médios níveis + ASAS (211 mm Feliz Deserto)
  # "20240102_00"   # ZCAS Sertão AL/SE
  # "20240527_00"   # POA pulso raso alísios (73 mm Maceió)
  # "20250517_12"   # DOL extremo maio/2025 (142,8 mm, init 12Z, GOES-19)
  # "20260510_00"   # DOL alerta vermelho maio/2026 (GOES-19)
  # "20260715_00"   # Frente fria inverno (GOES-19)
  # "20261026_00"   # Controle nulo / calor extremo 36,8 °C (GOES-19)
  # "20261123_00"   # Controle nulo seco RH<30% (GOES-19)
)

# EDITE AQUI após #18-#20 fecharem (formato "MP:PBL:ICLOUD"):
#   8:2:1  = Thompson + MYJ     |  8:5:1  = Thompson + MYNN
#   8:7:1  = Thompson + ACM2    |  6:5:1  = WSM6 + MYNN
#   10:7:1 = Morrison + ACM2
PHYSICS=(
  "8:2:1"
  "8:7:1"
  "10:7:1"
)

in_safe_window() {
  local hm=$(( 10#$(date -u +%H%M) ))
  (( hm >= 1300 || hm <= 115 ))
}

count_active_all() {
  gh run list -R "$REPO" --limit 40 --json status \
    --jq '[.[] | select(.status == "in_progress" or .status == "queued" or .status == "waiting")] | length'
}

count_active_hindcast() {
  gh run list -R "$REPO" --workflow "$WORKFLOW" --limit 30 --json status \
    --jq '[.[] | select(.status == "in_progress" or .status == "queued" or .status == "waiting")] | length'
}

count_last_24h() {
  local cutoff=$(( $(date +%s) - 86400 ))
  awk -v c="$cutoff" '$1 >= c { n++ } END { print n+0 }' "$LOG_FILE"
}

release_exists() {
  gh release view "$1" -R "$REPO" >/dev/null 2>&1
}

echo "=== Hindcast Batch Dispatcher v3 ($REPO / $WORKFLOW) ==="
echo "Janela UTC segura: 13:00-01:15Z | MAX_CONC=$MAX_CONCURRENT | Cota 24h=$DAILY_BUDGET | Dry-run=$DRY_RUN"
echo "Físicas (MP:PBL:ICLOUD): ${PHYSICS[*]}"
echo

for dt in "${DATES[@]}"; do
  for triple in "${PHYSICS[@]}"; do
    IFS=':' read -r mp pbl icloud <<< "$triple"
    tag="hindcast-${dt}-mp${mp}-pbl${pbl}"
    [[ "$pbl" == "5" && "$icloud" == "0" ]] && tag="${tag}-ic0"

    if release_exists "$tag"; then
      echo "[SKIP] Já existe release: $tag"
      continue
    fi

    if $DRY_RUN; then
      echo "[DRY-RUN] gh workflow run $WORKFLOW -R $REPO -f event_case=20261227_00 -f custom_init_date=${dt} -f run_hours=${RUN_HOURS} -f mp_physics=${mp} -f pbl_physics=${pbl} -f icloud_bl=${icloud} -f use_noaa_sst=true"
      continue
    fi

    while true; do
      if ! in_safe_window; then
        echo "[BLACKOUT $(date -u +%H:%MZ)] Fora da janela segura 13:00-01:15Z — pausando ${POLL_SECONDS}s..."
        sleep "$POLL_SECONDS"
        continue
      fi

      used_24h=$(count_last_24h)
      if (( used_24h >= DAILY_BUDGET )); then
        echo "[QUOTA $(date -u +%H:%MZ)] Cota diária atingida ($used_24h/$DAILY_BUDGET em 24h) — aguardando ${POLL_SECONDS}s..."
        sleep "$POLL_SECONDS"
        continue
      fi

      total_act=$(count_active_all)
      hc_act=$(count_active_hindcast)
      ops_act=$(( total_act - hc_act ))

      if (( ops_act > 0 )); then
        echo "[OPS-LOCK $(date -u +%H:%MZ)] $ops_act workflow(s) operacional(is) ativo(s) — aguardando ${POLL_SECONDS}s..."
        sleep "$POLL_SECONDS"
        continue
      fi

      if (( hc_act < MAX_CONCURRENT )); then
        break
      fi

      echo "[WAIT $(date -u +%H:%MZ)] $hc_act/$MAX_CONCURRENT hindcasts ativos (24h: $used_24h/$DAILY_BUDGET) — aguardando ${POLL_SECONDS}s..."
      sleep "$POLL_SECONDS"
    done

    echo "[RUN  $(date -u +%H:%MZ)] Disparando $tag..."
    gh workflow run "$WORKFLOW" -R "$REPO" \
      -f "event_case=20261227_00" \
      -f "custom_init_date=${dt}" \
      -f "run_hours=${RUN_HOURS}" \
      -f "mp_physics=${mp}" \
      -f "pbl_physics=${pbl}" \
      -f "icloud_bl=${icloud}" \
      -f "use_noaa_sst=true"

    printf '%s %s\n' "$(date +%s)" "$tag" >> "$LOG_FILE"
    sleep "$DISPATCH_GAP_SECONDS"
  done
done

echo
echo "=== Fila concluída ==="
