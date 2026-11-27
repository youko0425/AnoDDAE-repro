#!/bin/sh
# Confirm the trimming improvement; starts after queue5.
cd /home/user/AnoDDAE-repro
until grep -q QUEUE5_DONE results/queue5.log 2>/dev/null; do sleep 60; done
R="python3 -m anoddae_repro.runner --workers 4"
$R --exp impr_trim0.1_T50 --setting semi --seeds 0 --protocol dte --lite --tag _lite
$R --exp impr_trim0.1_T50 --setting unsup --seeds 0 --protocol dte2
echo QUEUE6_DONE
