#!/bin/bash
# Runs after the T = 50 ablation: waits until no runner process is alive, then starts T = 1000 (unsup).
cd "$(dirname "$0")/.."
# WAIT_FILE: output file of the previous run; it is written only when that run has finished
export ADBENCH_ROOT="D:/研究所/碩一/資料探勘/FInal/data_src/adbench_repo/adbench/datasets" PYTHONIOENCODING=utf-8
until [ -s "$WAIT_FILE" ] && ! powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*anoddae_repro.runner*' }) { exit 0 } else { exit 1 }"; do sleep 30; done
D:/conda_envs/anoddae/python.exe -m anoddae_repro.runner --exp abl1k_base abl1k_temb0 abl1k_temb32 abl1k_cosfix abl1k_trim0.1 abl1k_ddaec0.1 abl1k_ddaec0.5 \
  --setting unsup --seeds 0 1 2 --protocol dte2 --lite --workers 6 --tag _lite > results/ablation_T1000.log 2>&1
grep -c ERROR results/ablation_T1000.log; tail -n 1 results/ablation_T1000.log
