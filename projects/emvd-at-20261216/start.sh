#!/usr/bin/env bash
# Host-side launcher. A fresh output directory for every run.
set -eu
cd /data/workspace/projects/emvd-at-20261216
root=/data/workspace/results/emvd-at-20261216
exp=${1:-E0}
case "$exp" in E0|E1|E2|E3) ;; *) echo "Use E0, E1, E2 or E3"; exit 2;; esac
if [ "$#" -gt 0 ]; then shift; fi
id=$(mktemp -d "$root/$exp-XXXXXXXX")
name=${id##*/}
nohup bash docker.sh train.py --exp "$exp" --out "/save/$name/run" --lpips "$@" < /dev/null > "$id/train.log" 2>&1 &
echo "PID $!   GPU ${GPU:-3}   $name"
echo "tail -f $id/train.log"
