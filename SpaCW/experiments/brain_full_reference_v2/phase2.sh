#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=/data3/rhy/xenium_mouse_brain_tiny/brain_full_reference_v2/phase2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
proj=$(cd ../.. && pwd)
p="$proj/experiments/xenium_spatial_contrast"
export PYTHONPATH="$p:$p/neighbor_rna_v1:$proj:$proj/evaluation"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 RGL_USE_NULL=TRUE MPLBACKEND=Agg
export R_LIBS_USER="$proj/.spatial_contrast_r"
py=/data3/tjw/miniconda3/envs/countsdiff/bin/python
mkdir -p "$out/logs"
case ${1:-status} in
 run|check)
 exec 8>"$out/logs/job.lock"
 flock -n 8 || { echo "Phase 2 job already active";exit 1; }
 if [[ $1 == run ]];then
  gpu=${GPU:-1}
  [[ "$gpu" =~ ^[0-9]+$ ]]
  uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
  [[ "$uuid" == GPU-* && "$uuid" != *,* ]]
  export CUDA_VISIBLE_DEVICES="$uuid" CUDA_DEVICE_ORDER=PCI_BUS_ID
 else export CUDA_VISIBLE_DEVICES=""; fi
 j=$(mktemp -d "$out/logs/$1.XXXXXXXX")
 nohup bash "$PWD/phase2.sh" worker "$j" "$1" </dev/null >"$j/output.log" 2>&1 &
 echo "$!" >"$j/pid";echo "$j" >"$out/logs/latest"
 echo "Log $j/output.log"
 ;;
 worker)
 j=$2; trap 'rc=$?; echo "$rc" >"$j/exit_code.tmp"; mv "$j/exit_code.tmp" "$j/exit_code"; echo "Exit code: $rc"' EXIT
 echo "Mode $3 visible GPU $CUDA_VISIBLE_DEVICES"
 "$py" -B -u phase2.py "$3";;
 status|log)
 j=$(cat "$out/logs/latest")
 echo "$j"
 if [[ $1 == log ]];then tail -n 30 -f "$j/output.log";else
 tail -24 "$j/output.log"
 if [[ -s "$j/exit_code" ]];then echo "Exit code $(cat "$j/exit_code")";else ps -p "$(cat "$j/pid")" -o pid,stat,etime,args;fi
 if [[ -s "$out/phase2_complete.json" ]];then echo "Phase 2 manifest $out/phase2_complete.json";fi
 fi;;
 *) exit 2;;
esac
