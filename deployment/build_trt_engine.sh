#!/bin/bash
# FINAL engines for HRONLY_s0 (model_aux.onnx uploaded as final_model_aux.onnx, compose.onnx as
# final_compose.onnx). Runs detached; nothing else uses the GPU on this device meanwhile.
set -u
D="${CRISPMASK_WORK_DIR:-.}"
cd $D
TRT=/usr/src/tensorrt/bin/trtexec
LOG=$D/final_build.log
GPU=/sys/devices/platform/gpu.0/devfreq/17000000.gpu
say(){ echo "[$(date -u +%FT%TZ)] $*" >> $LOG; }
say "device: $(tr -d '\0' < /proc/device-tree/model)"
say "power mode: $(nvpmodel -q 2>/dev/null | head -1)"
say "gpu cur_freq=$(cat $GPU/cur_freq) max_freq=$(cat $GPU/max_freq)"
say "inputs: $(sha256sum final_model_aux.onnx final_compose.onnx | tr '\n' ' ')"
for f in final_fp16.engine final_compose.engine; do
  if [ -e $f ]; then say "REFUSING: $f already exists"; exit 1; fi
done

CMD1="$TRT --onnx=final_model_aux.onnx --saveEngine=final_fp16.engine --fp16 --builderOptimizationLevel=5 --memPoolSize=workspace:4096 --timingCacheFile=final_timing.cache --skipInference"
say "START final_fp16.engine :: $CMD1"
t0=$(date +%s); timeout 5400 $CMD1 > final_fp16_build.log 2>&1; rc=$?; t1=$(date +%s)
say "final_fp16.engine rc=$rc seconds=$((t1-t0)) size=$(stat -c%s final_fp16.engine 2>/dev/null || echo missing) sha256=$(sha256sum final_fp16.engine 2>/dev/null | cut -d' ' -f1)"
[ $rc -ne 0 ] && tail -5 final_fp16_build.log >> $LOG

CMD2="$TRT --onnx=final_compose.onnx --saveEngine=final_compose.engine --fp16 --builderOptimizationLevel=3 --memPoolSize=workspace:2048 --minShapes=coef:1x32 --optShapes=coef:10x32 --maxShapes=coef:300x32 --skipInference"
say "START final_compose.engine :: $CMD2"
t0=$(date +%s); timeout 1800 $CMD2 > final_compose_build.log 2>&1; rc=$?; t1=$(date +%s)
say "final_compose.engine rc=$rc seconds=$((t1-t0)) size=$(stat -c%s final_compose.engine 2>/dev/null || echo missing) sha256=$(sha256sum final_compose.engine 2>/dev/null | cut -d' ' -f1)"
[ $rc -ne 0 ] && tail -5 final_compose_build.log >> $LOG
say "gpu cur_freq=$(cat $GPU/cur_freq) at end"
say "FINAL_BUILD_DONE"
echo done > $D/FINAL_BUILD_DONE
