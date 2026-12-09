#!/usr/bin/env bash
set -euo pipefail

pid=${1:-74622}
dataset=${2:-TCGA-BLCA-20X}
if [[ ! $pid =~ ^[1-9][0-9]*$ ]]; then
    printf 'Usage: %s [PID] [DATASET]\n' "$0" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

process_start() {
    local state started
    read -r state started < <(LC_ALL=C ps -p "$pid" -o stat= -o lstart=) || return 1
    [[ $state != Z* && $state != X* ]] || return 1
    printf '%s\n' "$started"
}

if started=$(process_start); then
    printf 'Waiting for PID %s (%s)\n' "$pid" "$started"
    while [[ $(process_start) == "$started" ]]; do
        sleep 5
    done
fi

printf 'PID %s is no longer running. Starting five-fold training.\n' "$pid"
exec python run_survival.py --dataset "$dataset" --split-mode 5foldcv \
    --output "TCGA/$dataset/survival_5fold_block1.pt" \
    > survival_5fold_block1.txt 2>&1 < /dev/null
