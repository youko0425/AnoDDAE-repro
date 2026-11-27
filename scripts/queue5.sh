#!/bin/sh
# Remaining steps after the unsupervised lite sweep (replaces the tail of queue4). Resumable.
cd /home/user/AnoDDAE-repro
while pgrep -f "anoddae_repro.runner" > /dev/null; do sleep 20; done
R="python3 -m anoddae_repro.runner --workers 4"
LITE_EXPS="sched_cosine-official_T100 sched_cosine-fixed_T100 sched_linear_T100 sched_quadratic_T100 sched_sigmoid_T100 sched_exponential_T100 sweepT_5 sweepT_20 sweepT_50 sweepT_100 sweepT_300 sweepT_1000"
$R --exp $LITE_EXPS ddae_unsup_T1000_fullcheck impr_trim0.1_T1000 impr_trim0.1_T50 --setting unsup --seeds 0 --protocol dte2 --lite --tag _lite
# released-code data protocol
$R --exp ddae_semi_T50 --setting semi --seeds 0 --protocol repo --tag _repo
$R --exp ddae_unsup_T1000 --setting unsup --seeds 0 --protocol repo --tag _repo
# DDAE-C and DAE on the full protocol (1 seed)
$R --exp ddaec_semi_T50 dae_s0.1 dae_s0.5 --setting semi --seeds 0 --protocol dte
$R --exp ddaec_unsup_T1000 dae_s0.1 dae_s0.5 --setting unsup --seeds 0 --protocol dte2
echo QUEUE5_DONE
