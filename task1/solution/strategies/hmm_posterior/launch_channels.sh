#!/bin/bash
# Follower for the already-running queue_rest.sh instance (which parsed the
# pre-condrank QUEUE): throttled launch of the two new channel members.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
MAXJOBS=16
for item in condrank condsig; do
  while [ "$(pgrep -fc 'python3 (run_|ablate_)')" -ge "$MAXJOBS" ]; do
    sleep 20
  done
  case "$item" in
    condrank) nohup python3 ablate_famchannel3.py > /tmp/hsmm_logs/condrank.log 2>&1 & ;;
    condsig)  nohup python3 ablate_famchannel4.py > /tmp/hsmm_logs/condsig.log 2>&1 & ;;
  esac
  echo "$(date +%H:%M:%S) launched $item"
  sleep 5
done
echo "$(date +%H:%M:%S) channels launched"
