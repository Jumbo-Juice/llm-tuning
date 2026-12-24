"""Build checkable tasks from a seed, grade replies, and test the graders before any model runs.

    python grader_kit.py            self-test of the example tasks below
    python grader_kit.py --show 3   print the example prompts and gold replies for seed 3

Copy it, or import it from your benchmark: write one function per task (see the examples), then call
selftest([...]) and fix everything it reports before the first scored run. Standard library only.

A task function takes its own random.Random and returns a dict:
    prompt   what the model sees
    grade    function(reply) -> bool
    good     replies that must pass: include the forms a model really uses (units, bold, a short reason)
    bad      replies that must fail: near misses, rule violations
"""
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from decimal import ROUND_HALF_UP, Decimal


class Tie(Exception):
    """The drawn numbers have no single right answer; build() draws again."""


def winner(totals):
    """The key with the largest value. max() alone silently picks one of several tied winners."""
    ranked = sorted(totals, key=totals.get, reverse=True)
    if len(ranked) > 1 and totals[ranked[0]] == totals[ranked[1]]:
        raise Tie(ranked[:2])
    return ranked[0]


def build(task, seed):
    """Each task gets its own generator, so running a subset gives the same tasks as a full run."""
    for attempt in range(100):
        try:
            return task(random.Random(f"{task.__name__}:{seed}:{attempt}"))
        except Tie:
            continue
    raise RuntimeError(f"{task.__name__}: no draw without a tie for seed {seed}")


# ---- reading replies ---------------------------------------------------------------------------

def final_answer(reply):
    """Text after the last 'ANSWER:', without Markdown marks."""
    found = re.findall(r"ANSWER:[ \t]*(.+)", reply or "", re.I)
    return re.sub(r"[*`$]", "", found[-1]).strip().rstrip(".").strip() if found else ""


def is_number(want, units=()):
    """Accepts 1,234.50 / 1234.5 / '1234.50 kg'; compares exactly, as decimals."""
    def grade(reply):
        text = final_answer(reply).replace(",", "")
        for unit in units:
            text = re.sub(re.escape(unit), "", text, flags=re.I)
        return bool(re.fullmatch(r"\s*[-+]?\d+(\.\d+)?\s*", text)) and Decimal(text.strip()) == Decimal(str(want))
    return grade


def is_choice(want, choices):
    """Accepts the wanted value, also with a reason after it ('Ada (36,300)'); rejects a hedge
    that names a second candidate."""
    def grade(reply):
        text = final_answer(reply)
        named = [c for c in choices if re.search(rf"(?<!\w){re.escape(c)}(?!\w)", text, re.I)]
        return named == [want] and text.lower().startswith(want.lower())
    return grade


def fenced(reply, languages):
    """Contents of the code blocks in the reply. Models also write ```Python and ```SQL."""
    return re.findall(rf"```(?:{'|'.join(languages)})?[ \t]*\r?\n(.*?)```", reply or "", re.S | re.I)


def is_json(want):
    """Accepts the wanted value anywhere in the reply: bare, fenced, or between prose with brackets."""
    def grade(reply):
        reply, decoder, at = reply or "", json.JSONDecoder(), 0
        while at < len(reply):
            if reply[at] in "[{":
                try:
                    value, at = decoder.raw_decode(reply, at)
                    if value == want:
                        return True
                    continue
                except ValueError:
                    pass
            at += 1
        return False
    return grade


def passes(checks, banned=None, timeout=15):
    """Runs the last Python block of the reply plus the checks. NOT a sandbox: a clean folder, no
    variables that look like secrets, and a time limit are all it gives you. If the prompt forbids
    something, pass it as a regex in banned; a rule nobody checks is not a rule."""
    def grade(reply):
        blocks = fenced(reply, ("python", "py"))
        if not blocks or (banned and re.search(banned, blocks[-1])):
            return False
        env = {k: v for k, v in os.environ.items() if not re.search("KEY|TOKEN|SECRET|PASS", k, re.I)}
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "reply.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(blocks[-1] + "\n" + "\n".join(checks) + "\n")
            try:
                return subprocess.run([sys.executable, "-I", path], cwd=folder, env=env, timeout=timeout,
                                      stdin=subprocess.DEVNULL, capture_output=True).returncode == 0
            except subprocess.TimeoutExpired:
                return False
    return grade


# ---- the self-test -----------------------------------------------------------------------------

def selftest(tasks, seeds=range(1, 13)):
    """Returns a list of problems. Use at least the seeds you will score, because ties and odd
    values appear only on some of them."""
    problems = []
    for task in tasks:
        for seed in seeds:
            t, again = build(task, seed), build(task, seed)
            where = f"{task.__name__} seed {seed}"
            if t["prompt"] != again["prompt"]:
                problems.append(f"{where}: the same seed gives another prompt")
            if not t["good"] or not t["bad"]:
                problems.append(f"{where}: needs at least one good and one bad reply")
            problems += [f"{where}: rejects a right reply: {r!r}" for r in t["good"] if not t["grade"](r)]
            problems += [f"{where}: accepts a wrong reply: {r!r}" for r in ["", *t["bad"]] if t["grade"](r)]
    return problems


# ---- example tasks -----------------------------------------------------------------------------

def outage_cost(R):
    people = ["Ada", "Ben", "Cleo", "Dev"]
    rows = [(R.choice(people), R.randint(3, 95) * 100) for _ in range(9)]
    totals = {p: sum(c for q, c in rows if q == p) for p in people}
    best = winner(totals)
    other = next(p for p in people if p != best)
    return dict(
        prompt="\n".join(f"{p} fixed an outage that cost {c}." for p, c in rows)
        + '\nWho has the highest total cost? End with a line "ANSWER: <name only>".',
        grade=is_choice(best, people),
        good=[f"ANSWER: {best}", f"So...\n**ANSWER: {best}**", f"ANSWER: {best} ({totals[best]:,} in total)."],
        bad=[f"ANSWER: {other}", f"ANSWER: {best} or {other}", f"It is {best}."])


def invoice(R):
    n, price = R.randint(12, 40), R.randint(150, 900)
    total = (Decimal(n * price) * Decimal("1.07")).quantize(Decimal("0.01"), ROUND_HALF_UP)
    return dict(
        prompt=f"{n} chairs at {price} euros each, plus 7% tax. What is the total, to two decimals? "
        'End with a line "ANSWER: <amount>".',
        grade=is_number(total, units=("euros", "euro", "eur", "€")),
        good=[f"ANSWER: {total}", f"ANSWER: {total:,} euros", f"ANSWER: €{total:,}."],
        bad=[f"ANSWER: {total + 1}", f"ANSWER: {total} or {total + 1}"])


def adults(R):
    people = [{"name": n, "age": R.randint(10, 40)} for n in ("Ada", "Ben", "Cleo", "Dev", "Eli")]
    want = [p for p in people if p["age"] >= 18]
    text = json.dumps(want)
    return dict(
        prompt=json.dumps(people) + "\nReturn only the JSON array of the people aged 18 or older, in the same order.",
        grade=is_json(want),
        good=[text, f"```JSON\n{text}\n```", f"Here [filtered] it is: {text} {{done}}"],
        bad=[json.dumps(want + [{"name": "Zed", "age": 50}]), "[1]"])


def calculator(R):
    a, b = R.randint(2, 9), R.randint(2, 9)
    right = "def calc(s):\n    x, y = s.split('+')\n    return int(x) + int(y)\n"
    return dict(
        prompt='Write calc(s) for strings like "3+4". Do not use eval or exec. Reply with one Python code block.',
        grade=passes([f"assert calc('{a}+{b}') == {a + b}"], banned=r"\b(eval|exec)\s*\("),
        good=[f"```Python\n{right}```"],
        bad=["```python\ndef calc(s): return eval(s)\n```", "```python\ndef calc(s): return -1\n```", right])


EXAMPLES = [outage_cost, invoice, adults, calculator]

if __name__ == "__main__":
    if "--show" in sys.argv:
        for task in EXAMPLES:
            t = build(task, int(sys.argv[-1]))
            print(f"--- {task.__name__}\n{t['prompt']}\n=> {t['good'][0]}\n")
        sys.exit()
    found = selftest(EXAMPLES)
    print("\n".join(found) or f"SELFTEST ok: {len(EXAMPLES)} tasks, 12 seeds")
    sys.exit(bool(found))
