#!/bin/sh
# Consolidated remaining queue (replaces queue2b/queue3b after the unsup main run). Resumable.
cd /home/user/AnoDDAE-repro
while pgrep -f "anoddae_repro.runner" > /dev/null; do sleep 20; done
R="python3 -m anoddae_repro.runner --workers 4"
$R --exp ddae_unsup_T1000 --setting unsup --seeds 0 1 2 --protocol dte2      # leftovers, if any
# noise analysis (lite protocol) -- one call per setting so the 4 workers stay busy
LITE_EXPS="sched_cosine-official_T100 sched_cosine-fixed_T100 sched_linear_T100 sched_quadratic_T100 sched_sigmoid_T100 sched_exponential_T100 sweepT_5 sweepT_20 sweepT_50 sweepT_100 sweepT_300 sweepT_1000"
$R --exp $LITE_EXPS --setting semi --seeds 0 --protocol dte --lite --tag _lite
$R --exp $LITE_EXPS ddae_unsup_T1000_fullcheck impr_trim0.1_T1000 impr_trim0.1_T50 --setting unsup --seeds 0 --protocol dte2 --lite --tag _lite
# released-code data protocol (explains part of the gap to the paper)
$R --exp ddae_semi_T50 --setting semi --seeds 0 --protocol repo --tag _repo
$R --exp ddae_unsup_T1000 --setting unsup --seeds 0 --protocol repo --tag _repo
# DDAE-C and DAE on the full protocol
$R --exp ddaec_semi_T50 --setting semi --seeds 0 1 --protocol dte
$R --exp dae_s0.1 dae_s0.5 --setting semi --seeds 0 --protocol dte
$R --exp ddaec_unsup_T1000 dae_s0.1 dae_s0.5 --setting unsup --seeds 0 --protocol dte2
echo QUEUE4_DONE
# optional extras if there is time
$R --exp sweepT_10 sweepT_500 --setting semi --seeds 0 --protocol dte --lite --tag _lite
$R --exp sweepT_10 sweepT_500 impr_trim0.05_T1000 impr_trim0.05_T50 --setting unsup --seeds 0 --protocol dte2 --lite --tag _lite
echo QUEUE4_EXTRAS_DONE
