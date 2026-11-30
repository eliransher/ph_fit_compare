#!/bin/bash
# Submit every task file in tasks/resources.tsv as a SLURM job array, keep at
# most MAX_RUNNING fitting jobs running at once in total, and queue a collect
# job that runs after all of them have ended.
#
# Run from fair_compare/hpc_tau, after `python make_tasks.py`:
#   PARTITION=<partition> bash submit.sh                    # everything
#   PARTITION=<partition> ONLY=phfit_n20 bash submit.sh     # one task file
#   PARTITION=<partition> MAX_RUNNING=200 bash submit.sh    # smaller footprint
#   DRY_RUN=1 PARTITION=x bash submit.sh                    # print, submit nothing
# Find your partitions with:  check_my_partitions
#
# MAX_RUNNING (default 1000): total running jobs over all arrays.  Each array
#   gets a %throttle proportional to its number of tasks, so the throttles
#   add up to at most MAX_RUNNING.  The cluster's own per-user limits still
#   apply on top of this.
# MAX_ARRAY (default 1000): the largest array SLURM accepts (MaxArraySize);
#   longer task files are split into several arrays.
# RESULTS (default ../results).
set -euo pipefail
cd "$(dirname "$0")"
: "${PARTITION:?set PARTITION (see check_my_partitions)}"
RESULTS="${RESULTS:-$(cd .. && pwd)/results}"
MAX_RUNNING="${MAX_RUNNING:-1000}"
MAX_ARRAY="${MAX_ARRAY:-1000}"
mkdir -p logs "$RESULTS"

sb() { if [ -n "${DRY_RUN:-}" ]; then echo "[dry] sbatch $*" >&2; echo "$RANDOM"; else sbatch --parsable "$@"; fi; }

# total number of tasks that will be submitted (for the throttle shares)
total=0
while IFS=$'\t' read -r name cpus tl mem count; do
    [ -n "${ONLY:-}" ] && [ "$name" != "$ONLY" ] && continue
    total=$(( total + count ))
done < tasks/resources.tsv
[ "$total" -gt 0 ] || { echo "no tasks (run make_tasks.py; check ONLY)"; exit 1; }

jids=()
while IFS=$'\t' read -r name cpus tl mem count; do
    [ -n "${ONLY:-}" ] && [ "$name" != "$ONLY" ] && continue
    off=0
    while [ "$off" -lt "$count" ]; do
        m=$(( count - off < MAX_ARRAY ? count - off : MAX_ARRAY ))
        thr=$(( MAX_RUNNING * m / total )); [ "$thr" -lt 1 ] && thr=1
        jid=$(sb --partition="$PARTITION" --job-name="pc_$name" \
              --array="1-$m%$thr" --cpus-per-task="$cpus" --time="$tl" --mem="$mem" \
              --export=ALL,TASKS="$(pwd)/tasks/$name.txt",OFFSET="$off",RESULTS="$RESULTS" \
              run_array.sbatch)
        echo "$name: tasks $((off + 1))-$((off + m)), at most $thr at once -> job $jid ($cpus cores, $tl, $mem)"
        jids+=("$jid")
        off=$(( off + m ))
    done
done < tasks/resources.tsv

dep=$(IFS=:; echo "${jids[*]}")
cj=$(sb --partition="$PARTITION" --dependency="afterany:$dep" \
      --export=ALL,RESULTS="$RESULTS" collect.sbatch)
echo "collect -> job $cj (starts when all ${#jids[@]} arrays have ended)"
echo "watch:   squeue -u \$USER        progress: ls $RESULTS | wc -l"
