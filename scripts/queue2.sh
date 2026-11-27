#!/bin/sh
# Re-prioritised queue (replaces queue.sh after its first step). Resumable.
cd /home/user/AnoDDAE-repro
while pgrep -f "anoddae_repro.runner" > /dev/null; do sleep 20; done
R="python3 -m anoddae_repro.runner --workers 4"
$R --exp ddae_semi_T50 --setting semi --seeds 0 1 2 3 4 --protocol dte          # (finishes leftovers, if any)
python3 scripts/knn_scores.py semi 0,1,2,3,4
python3 scripts/knn_scores.py unsup 0,1,2,3,4
$R --exp ddae_unsup_T1000 --setting unsup --seeds 0 1 2 3 4 --protocol dte2
for S in cosine-official cosine-fixed linear quadratic sigmoid exponential; do
  $R --exp sched_${S}_T100 --setting semi --seeds 0 --protocol dte --lite --tag _lite
  $R --exp sched_${S}_T100 --setting unsup --seeds 0 --protocol dte2 --lite --tag _lite
done
for T in 5 10 20 50 100 300 500 1000; do
  $R --exp sweepT_$T --setting semi --seeds 0 --protocol dte --lite --tag _lite
  $R --exp sweepT_$T --setting unsup --seeds 0 --protocol dte2 --lite --tag _lite
done
$R --exp ddae_unsup_T1000_fullcheck --setting unsup --seeds 0 --protocol dte2 --lite --tag _lite
$R --exp ddaec_semi_T50 --setting semi --seeds 0 1 2 --protocol dte
$R --exp ddaec_unsup_T1000 --setting unsup --seeds 0 1 --protocol dte2
$R --exp dae_s0.1 dae_s0.5 --setting semi --seeds 0 --protocol dte
$R --exp dae_s0.1 dae_s0.5 --setting unsup --seeds 0 --protocol dte2
echo QUEUE2_DONE
