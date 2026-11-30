#!/bin/bash
# Submit every task file listed in tasks/resources.tsv as SLURM job arrays.
# Run from fair_compare/hpc_tau:
#   PARTITION=<your partition> bash submit.sh            # everything
#   PARTITION=... ONLY=phfit_n20 bash submit.sh          # one task file
# Find your partitions with:  check_my_partitions
# Optional: RESULTS=<folder> (default ../results), MAX_ARRAY (default 1000).
set -euo pipefail
cd "$(dirname "$0")"
: "${PARTITION:?set PARTITION (see check_my_partitions)}"
RESULTS="${RESULTS:-$(cd .. && pwd)/results}"
MAX_ARRAY="${MAX_ARRAY:-1000}"
mkdir -p logs "$RESULTS"

while IFS=$'\t' read -r name cpus tl count; do
    [ -n "${ONLY:-}" ] && [ "$name" != "$ONLY" ] && continue
    off=0
    while [ "$off" -lt "$count" ]; do
        m=$(( count - off < MAX_ARRAY ? count - off : MAX_ARRAY ))
        jid=$(sbatch --parsable --partition="$PARTITION" --job-name="pc_$name" \
              --array=1-"$m" --cpus-per-task="$cpus" --time="$tl" \
              --export=ALL,TASKS="$(pwd)/tasks/$name.txt",OFFSET="$off",RESULTS="$RESULTS" \
              run_array.sbatch)
        echo "$name: tasks $((off + 1))-$((off + m)) -> job $jid ($cpus cores, $tl)"
        off=$(( off + m ))
    done
done < tasks/resources.tsv
