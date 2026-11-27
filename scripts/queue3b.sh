#!/bin/sh
# Protocol-effect check + improvement experiments; starts after queue2 has finished.
cd /home/user/AnoDDAE-repro
until grep -q QUEUE2_DONE results/queue2.log 2>/dev/null; do sleep 60; done
R="python3 -m anoddae_repro.runner --workers 4"
# same model, released-code data protocol (random 50% normal split, scaler on all rows, unsup train=test)
$R --exp ddae_semi_T50 --setting semi --seeds 0 --protocol repo --tag _repo
$R --exp ddae_unsup_T1000 --setting unsup --seeds 0 --protocol repo --tag _repo
for Q in 0.1 0.05; do
  $R --exp impr_trim${Q}_T1000 --setting unsup --seeds 0 --protocol dte2 --lite --tag _lite
  $R --exp impr_trim${Q}_T50 --setting unsup --seeds 0 --protocol dte2 --lite --tag _lite
done
echo QUEUE3_DONE
