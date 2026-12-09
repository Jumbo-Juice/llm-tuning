"""Find verbatim repetition loops in model output.

Usage:
  python -I loop_stats.py <file> [--span 200] [--line 40] [--repeats 3]

<file> can be:
  - plain text (one reasoning block or answer)
  - an Open WebUI chat export (.json): every assistant reasoning/message block is checked
  - JSON Lines with "reasoning" and/or "content" fields (e.g. replay results)

For each block it reports length, the first point where a loop is detectable, the loop period
(distance between copies), how many copies there are, and the repeated text. The two rules are the
ones a streaming loop-breaker filter can use, so a block flagged here would have been cut by it:
  span: the last N characters already occur earlier, without overlap (and hold >= 20 distinct chars)
  line: a line of >= L characters (>= 12 distinct chars) occurs R times
"""
import argparse
import collections
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")


def blocks_from(path):
    raw = open(path, encoding="utf-8").read()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = None
        lines = raw.splitlines()
        if lines and all(l.strip().startswith("{") for l in lines if l.strip()):
            for i, l in enumerate(lines):
                if not l.strip():
                    continue
                rec = json.loads(l)
                for key in ("reasoning", "reasoning_content", "content"):
                    if isinstance(rec.get(key), str) and rec[key]:
                        yield f"line {i + 1} {key}", rec[key]
            return
    if data is None:
        yield "text", raw
        return
    chats = data if isinstance(data, list) else [data]
    for c in chats:
        chat = c.get("chat", c)
        title = (chat.get("title") or "")[:50]
        msgs = (chat.get("history") or {}).get("messages") or {}
        for mid, m in msgs.items():
            if m.get("role") != "assistant":
                continue
            outs = m.get("output") or []
            if outs:
                for j, o in enumerate(outs):
                    if o.get("type") in ("reasoning", "message"):
                        text = "".join(x.get("text", "") for x in (o.get("content") or []))
                        if text:
                            yield f"{title} | {mid[:8]} out[{j}] {o['type']}", text
            elif m.get("content"):
                yield f"{title} | {mid[:8]} content", m["content"]


def span_hit(text, span):
    """First offset at which the trailing `span` chars already occurred earlier (no overlap)."""
    step = 16
    for end in range(2 * span, len(text) + 1, step):
        tail = text[end - span:end]
        if len(set(tail)) < 20:
            continue
        first = text.find(tail, 0, end - span)
        if first != -1:
            return end, (end - span) - first, tail
    return None


def line_hit(text, min_len, repeats):
    cnt = collections.Counter()
    pos = 0
    for line in text.splitlines(keepends=True):
        pos += len(line)
        s = line.strip()
        if len(s) >= min_len and len(set(s)) >= 12:
            cnt[s] += 1
            if cnt[s] >= repeats:
                return pos, s, cnt
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--span", type=int, default=200)
    ap.add_argument("--line", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    n = flagged = 0
    for label, text in blocks_from(a.file):
        n += 1
        sh = span_hit(text, a.span)
        lh = line_hit(text, a.line, a.repeats)
        if not sh and not lh:
            continue
        flagged += 1
        print(f"== LOOP  {label}  ({len(text):,} chars)")
        if sh:
            end, period, tail = sh
            copies = text.count(text[end - a.span:end])
            print(f"   span rule fired at char {end:,}; period ~{period:,} chars; "
                  f"that {a.span}-char span occurs {copies}x in the block")
            wasted = len(text) - end
            print(f"   a breaker would have saved ~{wasted:,} chars (~{wasted // 4:,} tokens)")
            print("   repeated text:", tail.replace("\n", "\\n")[:160])
        if lh:
            pos, s, cnt = lh
            total = sum(1 for l in text.splitlines() if l.strip() == s)
            print(f"   line rule fired at char {pos:,}; line occurs {total}x in total: {s[:120]}")
    print(f"-- {flagged} of {n} blocks show a verbatim loop")


if __name__ == "__main__":
    main()
