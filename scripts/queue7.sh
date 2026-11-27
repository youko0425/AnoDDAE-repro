#!/bin/sh
# DDAE-C alpha sensitivity (lite protocol); starts after queue6.
cd /home/user/AnoDDAE-repro
until grep -q QUEUE6_DONE results/queue6.log 2>/dev/null; do sleep 60; done
python3 -m anoddae_repro.runner --workers 4 --exp ddaec_semi_T50 ddaec0.1_semi_T50 ddaec0.01_semi_T50 --setting semi --seeds 0 --protocol dte --lite --tag _lite
echo QUEUE7_DONE
