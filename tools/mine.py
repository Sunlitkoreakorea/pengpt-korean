"""Your own hand: lines to write on web/record.html, and what you wrote there turned into words to train on.

python -m tools.mine prompts                                   # web/record_lines.json, the lines the page asks for
python -m tools.mine convert --src pengpt-ko-lines.json --writer me --out data/me.hand.parquet

The page shows one line at a time; you write it with a pen (or a finger) on a tablet or a phone, leaving a clear gap between words,
and it keeps every line in the browser until you save them all as one JSON file. convert cuts each line into its words at the gaps
between them, as tools/korean.py convert cuts the lines of the Korean data, and writes them as the writer --writer, to train beside
data/korean6.hand.parquet. prompts picks lines of the Korean data that are short enough for a phone, in an order that brings in the
syllables Korean uses most as early as it can, so a few dozen lines already hold most of what a model needs to see written.
"""
import argparse
import json
import os
import sys
import unicodedata
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from strokes import save_strokes  # noqa: E402
from tools.korean import cut, frame, lines  # noqa: E402

KEEP_OUT = {"가족과 민족, 조선을 좋아하는 존재", "주말에 좀 쉬자", "안녕하세요. 민족사관고등학교 기말고사가 다음 주에 시작됩니다.",
            "하늘을 우러러 한 점 부끄럼이 없기를"}  # the sentences the README draws, so a model can be judged on what it was not shown


def prompts(args):
    import pyarrow.parquet as pq
    texts = pq.read_table(args.src, columns=["text"]).column("text").to_pylist()
    count = Counter(c for t in texts for c in t if "가" <= c <= "힣")
    pool = sorted({t.strip() for t in texts if args.min <= len(t.strip()) <= args.max and len(t.split()) >= 2 and t.strip() not in KEEP_OUT})
    seen, chosen = Counter(), []
    rng = np.random.default_rng(args.seed)
    pool = [pool[i] for i in rng.permutation(len(pool))]
    while pool and len(chosen) < args.n:
        # the line whose syllables are the most used and the least written yet, per syllable, so lines stay short
        gain = [sum(count[c] / (1 + 3 * seen[c]) for c in t if "가" <= c <= "힣") / max(1, len(t)) for t in pool]
        k = int(np.argmax(gain))
        t = pool.pop(k)
        chosen.append(t)
        seen.update(c for c in t if "가" <= c <= "힣")
    covered = sum(count[c] for c in seen) / sum(count.values())
    json.dump({"lines": chosen, "source": "korean-handwriting-strokes (CC BY-SA 4.0), lines of Wikipedia text"}, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=0)
    first = set(c for t in chosen[:50] for c in t if "가" <= c <= "힣")
    print(f"{len(chosen)} lines, {len(seen)} syllables; the first 50 lines hold syllables making up "
          f"{sum(count[c] for c in first) / sum(count.values()):.0%} of the Korean data, all of them {covered:.0%}: {args.out}")


def recorded(path):
    """(n, text, strokes) for each line saved by web/record.html, strokes as arrays of x, y in the page's pixels, y down."""
    data = json.load(open(path, encoding="utf-8"))
    for n, line in enumerate(data["lines"]):
        strokes = [np.c_[s["x"], s["y"]].astype(float) for s in line["strokes"] if len(s["x"])]
        if strokes and line.get("text", "").strip():
            yield n, unicodedata.normalize("NFC", line["text"].strip()), strokes


def convert(args):
    out, why = [], Counter()
    for n, text, strokes in recorded(args.src):
        got, height = cut(text, strokes)
        if got is None:
            why[height] += 1
            continue
        for k, (word, parts) in enumerate(got):
            out.append({"id": f"{args.writer}/{n}/{k}", "label": word, "writer": args.writer, "strokes": frame(parts, height)})
        why["kept"] += 1
    total = sum(why.values())
    print(f"{why['kept']} of {total} lines kept, {len(out)} words; dropped: "
          + (", ".join(f"{k} {v}" for k, v in why.most_common() if k != "kept") or "none"))
    if not out:
        raise SystemExit("no line could be cut into its words; leave a clear gap between words")
    save_strokes(out, args.out)
    print(args.out)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("prompts")
    q.add_argument("--src", default="data/raw_ko/recordings.parquet")
    q.add_argument("--out", default="web/record_lines.json")
    q.add_argument("--n", type=int, default=400)
    q.add_argument("--min", type=int, default=9)
    q.add_argument("--max", type=int, default=20)
    q.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("convert")
    c.add_argument("--src", required=True, help="the JSON file web/record.html saved")
    c.add_argument("--writer", default="me")
    c.add_argument("--out", default="data/me.hand.parquet")
    args = p.parse_args()
    {"prompts": prompts, "convert": convert}[args.cmd](args)


if __name__ == "__main__":
    main()
