#!/bin/bash
# Launch remaining mega15 configs + condmar as running jobs finish.
# Keeps total python3 workers <= MAXJOBS (leave 4+ cores idle on a 22-core box).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
MAXJOBS=16
QUEUE=("B:2" "B:3" "B:4" "M2:0" "M2:1" "M2:2" "M2:3" "M2:4" "CONDMAR" "CONDRANK" "CONDSIG")
for item in "${QUEUE[@]}"; do
  while [ "$(pgrep -fc 'python3 (run_|ablate_)')" -ge "$MAXJOBS" ]; do
    sleep 20
  done
  if [ "$item" = "CONDMAR" ]; then
    nohup python3 ablate_famchannel2.py > /tmp/hsmm_logs/condmar.log 2>&1 &
  elif [ "$item" = "CONDRANK" ]; then
    nohup python3 ablate_famchannel3.py > /tmp/hsmm_logs/condrank.log 2>&1 &
  else
    nohup python3 run_mega15.py --only "$item" > "/tmp/hsmm_logs/mega_${item/:/_}.log" 2>&1 &
  fi
  echo "$(date +%H:%M:%S) launched $item"
  sleep 5
done
echo "$(date +%H:%M:%S) queue drained"
