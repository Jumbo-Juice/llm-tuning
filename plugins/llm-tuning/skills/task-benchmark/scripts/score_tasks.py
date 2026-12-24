"""Compare setups by seconds per correctly completed task.

    python score_tasks.py current="runs/current-*.jsonl" new="runs/new-*.jsonl"

Each line of a file is one finished task: {"kind": "chat", "task": "invoice", "rep": 1, "ok": true, "s": 12.3}
  kind  the kind of work; pairs are resampled inside each kind        rep  the repetition (its seed)
  s     seconds the task took, also when it failed                    note optional, printed for a failure
The first setup is the reference. Options: --margin 8 (points of completed tasks that count as clearly
worse), --draws 10000. Standard library only.
"""
import glob
import json
import math
import random
import sys


def load(pattern):
    rows = {}
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no files match {pattern}")
    for name in files:
        with open(name, encoding="utf-8") as f:
            for line in filter(str.strip, f):
                r = json.loads(line)
                key = (r["kind"], r["task"], r["rep"])
                if key in rows:
                    sys.exit(f"{name}: {key} appears twice; keep one run per task and repetition")
                rows[key] = r
    return rows


def cost(rows):
    """All time spent, failures included, per completed task."""
    done = sum(bool(r["ok"]) for r in rows)
    return sum(r["s"] for r in rows) / done if done else math.inf


def ratio(new, old):
    a, b = cost(new), cost(old)
    return math.nan if a == b == math.inf else a / b


def sign_test(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n)


def interval(old, new, keys, draws, whole_tasks):
    """95% bootstrap interval of the cost ratio, paired, resampled inside each kind of work.
    whole_tasks=False draws (task, repetition) pairs: would these tasks give this again?
    whole_tasks=True  draws tasks with all their repetitions: would other tasks like these?"""
    rng, groups = random.Random(1), {}
    for k in keys:
        unit = k[1] if whole_tasks else k
        groups.setdefault(k[0], {}).setdefault(unit, []).append(k)
    pools = [list(g.values()) for g in groups.values()]
    out = []
    for _ in range(draws):
        pick = [k for pool in pools for unit in rng.choices(pool, k=len(pool)) for k in unit]
        x = ratio([new[k] for k in pick], [old[k] for k in pick])
        if not math.isnan(x):
            out.append(x)
    out.sort()
    return (out[int(0.025 * len(out))], out[min(len(out) - 1, int(0.975 * len(out)))]) if out else (0, math.inf)


def main(argv):
    options, setups = {"--margin": 8.0, "--draws": 10000.0}, {}
    args = iter(argv)
    for a in args:
        if a in options:
            options[a] = float(next(args))
        elif "=" in a:
            name, pattern = a.split("=", 1)
            setups[name] = load(pattern)
        else:
            sys.exit(__doc__)
    if not setups:
        sys.exit(__doc__)

    kinds = sorted({k[0] for rows in setups.values() for k in rows})
    for name, rows in setups.items():
        print(f"{name}: {sum(bool(r['ok']) for r in rows.values())}/{len(rows)} completed, "
              f"{cost(rows.values()):.1f} s per completed task")
        for kind in kinds:
            part = [r for k, r in rows.items() if k[0] == kind]
            if part:
                print(f"    {kind:10} {sum(bool(r['ok']) for r in part)}/{len(part)}, {cost(part):.1f} s, "
                      f"{sum(r['s'] for r in part) / max(1e-9, sum(r['s'] for r in rows.values())):.0%} of the time")
    print("\nFailures: read each one before believing a number")
    for name, rows in setups.items():
        for k, r in sorted(rows.items(), key=str):
            if not r["ok"]:
                print(f"    {name} {k[0]}/{k[1]} rep {k[2]} {r['s']:.0f} s {str(r.get('note', ''))[:160]}")

    (first, old), *others = setups.items()
    for name, new in others:
        keys = sorted(set(old) & set(new), key=str)
        if not keys:
            sys.exit(f"{name} and {first} share no task")
        left_out = len(set(old) ^ set(new))
        better = sum(bool(new[k]["ok"]) and not old[k]["ok"] for k in keys)
        worse = sum(bool(old[k]["ok"]) and not new[k]["ok"] for k in keys)
        p, gap = sign_test(better, worse), 100 * (better - worse) / len(keys)
        print(f"\n{name} against {first}: {len(keys)} pairs" + (f" ({left_out} unpaired rows left out)" if left_out else ""))
        print(f"    quality: only {name} right {better}, only {first} right {worse}, gap {gap:+.1f} points, sign test p={p:.3f}")
        x = ratio([new[k] for k in keys], [old[k] for k in keys])
        spans = [interval(old, new, keys, int(options["--draws"]), w) for w in (False, True)]
        print(f"    seconds per completed task: x{x:.3f}, 95% {spans[0][0]:.3f} to {spans[0][1]:.3f} "
              f"(these tasks), {spans[1][0]:.3f} to {spans[1][1]:.3f} (tasks like these)")
        if p < 0.05 or abs(gap) >= options["--margin"]:
            print(f"    -> quality differs: {name if gap > 0 else first} completes more; time does not decide")
        elif spans[0][0] > 1 or spans[0][1] < 1:
            print(f"    -> quality not separated; {name if x < 1 else first} is faster per completed task")
        else:
            print("    -> no difference shown: run more passes or keep the simpler setup")


if __name__ == "__main__":
    main(sys.argv[1:])
