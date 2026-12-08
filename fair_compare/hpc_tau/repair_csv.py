"""Repair per-case result CSVs whose rows have two different layouts.

cmd_spem / cmd_okamura append one row per start with header=not exists. A failed
start writes 4 columns (method,variant,start,error), a good start ~17. When the
first row of a file is a failure, the header has 4 columns and every later good
row is unparseable (pandas: ParserError, or silently dropped with
on_bad_lines="skip"). This script rewrites each such file with one layout:
the good-row columns + "error". Originals are kept as <file>.orig.

    python repair_csv.py <results_dir> [--dry]
"""
import csv, glob, os, shutil, sys
csv.field_size_limit(10**8)

EV = ["common_nll", "paper_W", "paper_TV", "paper_maxdev", "emd", "tv", "max_dev", "fit_mean"]
SCHEMA = {
    "spem": ["method", "variant", "start", "own_obj", "iter", "converged", "cpu_s", "wall_s", "structure"] + EV,
    "okamura": ["method", "variant", "start", "own_obj", "llf", "iter", "converged", "cpu_s", "wall_s",
                "structure"] + EV,
}
ERR = ["method", "variant", "start", "error"]


def repair(path, dry):
    kind = "spem" if os.path.basename(path).startswith("spem") else "okamura"
    if os.path.getsize(path) == 0:
        return "zero_bytes", 0, 0, 0
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows = [r for r in csv.reader(f) if r]
    hdr = rows[0]
    if hdr[:3] != ["method", "variant", "start"]:
        return "no_header", 0, 0, 0
    if "error" in hdr and len(hdr) > 4:
        return "already_ok", 0, 0, 0
    full = hdr if len(hdr) > 4 else SCHEMA[kind]
    good, bad, other = {}, {}, 0
    for r in rows[1:]:
        if r[:3] == ["method", "variant", "start"]:
            continue
        if len(r) == len(full):
            good[r[2]] = dict(zip(full, r))
        elif len(r) == 4:
            bad[r[2]] = dict(zip(ERR, r))
        else:
            other += 1
    mixed = len(hdr) == 4 and good or len(hdr) > 4 and bad
    if not mixed:
        return "consistent", len(good), len(bad), other
    for s in good:                      # a start that later succeeded is not a failure
        bad.pop(s, None)
    if not dry:
        if not os.path.exists(path + ".orig"):
            shutil.copy2(path, path + ".orig")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=full + ["error"], restval="")
            w.writeheader()
            for r in list(good.values()) + list(bad.values()):
                w.writerow(r)
    return "repaired", len(good), len(bad), other


def main():
    root, dry = sys.argv[1], "--dry" in sys.argv
    from collections import Counter
    st, tot = Counter(), Counter()
    for p in sorted(glob.glob(os.path.join(root, "*", "*.csv"))):
        b = os.path.basename(p)
        if not (b.startswith("spem_") or b.startswith("okamura_")):
            continue
        s, ng, nb, no = repair(p, dry)
        key = (b, s)
        st[key] += 1
        tot[key + ("good",)] += ng
        tot[key + ("failed",)] += nb
        tot[key + ("other",)] += no
    print(("DRY RUN " if dry else "") + "file / status / files / good rows / failed rows / other rows")
    for (b, s), n in sorted(st.items()):
        print(f"{b:26s} {s:12s} {n:5d} {tot[(b, s, 'good')]:8d} {tot[(b, s, 'failed')]:7d} {tot[(b, s, 'other')]:5d}")


if __name__ == "__main__":
    main()
