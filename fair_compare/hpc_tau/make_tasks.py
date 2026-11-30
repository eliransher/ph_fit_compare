"""
Write the task lists for the SLURM job arrays: one file per (method, size),
one line of fair_compare.py arguments per fitting case, plus resources.tsv
with the cores / time limit that submit.sh requests for each file.

    python make_tasks.py                       # all 262 traces x n=20,50,70, cheap methods
    python make_tasks.py --okamura_ph          # + Okamura general-PH EM on a subset
    python make_tasks.py --groups cox_trace --ixs 0-4 --sizes 20

Every case is resumable: re-running a task skips the starts already in its CSV.
"""
import argparse
import os
import pickle

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
GROUPS = ["cox_trace", "general_trace", "hyper_traces_arr", "mixed_trace",
          "quasi_hyper_traces_arr_fixed"]

# (cores, time limit, memory) per method and size.  Rough, from the n=20 runs
# on one trace (PhFit 324 CPU-s, SPEM-Fit ~2300 CPU-s per setup, Okamura CF1
# 21 s, Okamura general PH ~2100 CPU-s per start), scaled up for n=50/70 with
# margin.  Adjust after the first wave (sacct shows the real elapsed times).
RES = {
    ("phfit", 20): (8, "02:00:00", "8G"), ("phfit", 50): (8, "08:00:00", "12G"),
    ("phfit", 70): (8, "16:00:00", "16G"),
    ("spem_paper", 20): (8, "02:00:00", "8G"), ("spem_paper", 50): (8, "08:00:00", "8G"),
    ("spem_paper", 70): (8, "16:00:00", "8G"),
    ("spem_free", 20): (8, "02:00:00", "8G"), ("spem_free", 50): (8, "08:00:00", "8G"),
    ("spem_free", 70): (8, "16:00:00", "8G"),
    ("okamura_cf1", 20): (1, "01:00:00", "4G"), ("okamura_cf1", 50): (1, "06:00:00", "4G"),
    ("okamura_cf1", 70): (1, "12:00:00", "4G"),
    ("okamura_ph", 20): (8, "24:00:00", "8G"), ("okamura_ph", 50): (8, "72:00:00", "8G"),
    ("okamura_ph", 70): (8, "72:00:00", "8G"),
}

ARGS = {
    "phfit": "phfit --k 250",
    "spem_paper": "spem --variant paper --k 250",
    "spem_free": "spem --variant free --k 250",
    "okamura_cf1": "okamura --model cf1 --k 1",          # deterministic: one run
    "okamura_ph": "okamura --model ph --k 25",           # random starts, raw samples
}


def parse_range(s, n):
    if s == "all":
        return list(range(n))
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [i for i in out if i < n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--ixs", default="all", help="trace indices per group, e.g. 0-9 or all")
    ap.add_argument("--sizes", default="20,50,70")
    ap.add_argument("--methods", default="phfit,spem_paper,spem_free,okamura_cf1")
    ap.add_argument("--okamura_ph", action="store_true",
                    help="also Okamura general-PH EM (25 starts) on --ph_ixs traces at --ph_sizes")
    ap.add_argument("--ph_ixs", default="0-9")
    ap.add_argument("--ph_sizes", default="20,50")
    ap.add_argument("--out", default=os.path.join(HERE, "tasks"))
    a = ap.parse_args()

    n_traces = {}
    for g in a.groups.split(","):
        with open(os.path.join(DATA, g + ".pkl"), "rb") as f:
            n_traces[g] = len(pickle.load(f))

    plan = [(m, int(n), a.ixs) for m in a.methods.split(",") for n in a.sizes.split(",")]
    if a.okamura_ph:
        plan += [("okamura_ph", int(n), a.ph_ixs) for n in a.ph_sizes.split(",")]

    os.makedirs(a.out, exist_ok=True)
    res_lines = []
    total = 0
    for m, n, ixs in plan:
        lines = [f"{ARGS[m]} --group {g} --ix {i} --n {n}"
                 for g in a.groups.split(",") for i in parse_range(ixs, n_traces[g])]
        name = f"{m}_n{n}"
        with open(os.path.join(a.out, name + ".txt"), "w", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        cpus, tl, mem = RES[(m, n)]
        res_lines.append(f"{name}\t{cpus}\t{tl}\t{mem}\t{len(lines)}")
        total += len(lines)
        print(f"{name:18s} {len(lines):5d} tasks  {cpus} cores  {tl}  {mem}")
    with open(os.path.join(a.out, "resources.tsv"), "w", newline="\n") as f:
        f.write("\n".join(res_lines) + "\n")
    print(f"total {total} tasks in {a.out}")


if __name__ == "__main__":
    main()
