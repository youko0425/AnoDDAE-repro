#!/bin/sh
# Priority-ordered experiment queue (4 single-thread workers).  Resumable: re-running skips finished jobs.
cd /home/user/AnoDDAE-repro
R="python3 -m anoddae_repro.runner --workers 4"
# 1) main reproduction, paper Table 1 (5 seeds as in the paper)
$R --exp ddae_semi_T50 --setting semi --seeds 0 1 2 3 4 --protocol dte
$R --exp ddae_unsup_T1000 --setting unsup --seeds 0 1 2 3 4 --protocol dte2
# 2) DDAE-C (not in the released code), 3 seeds
$R --exp ddaec_semi_T50 --setting semi --seeds 0 1 2 --protocol dte
$R --exp ddaec_unsup_T1000 --setting unsup --seeds 0 1 2 --protocol dte2
# 3) noise analysis on the lite protocol (1 file per CV/NLP family, max 10k rows), 1 seed
for T in 5 10 20 50 100 300 500 1000; do
  $R --exp sweepT_$T --setting semi --seeds 0 --protocol dte --lite --tag _lite
  $R --exp sweepT_$T --setting unsup --seeds 0 --protocol dte2 --lite --tag _lite
done
for S in linear quadratic sigmoid exponential cosine-official cosine-fixed; do
  $R --exp sched_${S}_T100 --setting semi --seeds 0 --protocol dte --lite --tag _lite
  $R --exp sched_${S}_T100 --setting unsup --seeds 0 --protocol dte2 --lite --tag _lite
done
$R --exp ddae_unsup_T1000_fullcheck --setting unsup --seeds 0 --protocol dte2 --lite --tag _lite
# 4) DAE baselines, 2 seeds
$R --exp dae_s0.1 dae_s0.5 --setting semi --seeds 0 1 --protocol dte
$R --exp dae_s0.1 dae_s0.5 --setting unsup --seeds 0 1 --protocol dte2
echo QUEUE_DONE
