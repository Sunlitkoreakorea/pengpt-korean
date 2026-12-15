"""Keep the words of the writer's own ink that a Korean OCR reader can read, so a model trained on them writes more legibly.

python -m tools.neat score --src data/korean2.hand.parquet --out data/korean2.ocr.json
python -m tools.neat keep --src data/korean2.hand.parquet --scores data/korean2.ocr.json --max_error 0.5 --out data/korean3.hand.parquet
python -m tools.neat keep --max_error 0.25 --tag /clear --out data/korean2.clear.hand.parquet   # a second copy of the clearest words
python -m tools.neat keep --misread ㅈ --out data/korean4.hand.parquet                              # and no ㅈ that reads as ㄱ
python -m tools.neat keep --misread ㅈ --clear ㅈ --tag /jieut --out data/korean4.jieut.hand.parquet  # a second copy of clear ㅈ

The writer runs some letters together when writing fast: in 족, 가족, 민족 the ㅈ comes out as a ㄱ with a tick and the word reads as
즉 or 곡. A model trained on that ink learns the habit with the rest. EasyOCR reads every word (score) as tools/korean.py legible does,
and keep writes the words whose jamo error is at most --max_error, so that what the model learns most of is the writer at their
clearest. The scores are kept so the cut can be moved without reading the words again.
"""
import argparse
import json
import os
import sys
import time
import unicodedata

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from strokes import read_strokes, save_strokes, to_points  # noqa: E402


def plain(text):
    """Letters and digits of a word, with Hangul split into its jamo."""
    return unicodedata.normalize("NFD", "".join(c for c in text if c.isalnum()))


def score(args):
    import torch
    import easyocr
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from legible import distance, picture
    recs = read_strokes(args.src)
    if args.limit:
        recs = recs[:args.limit]
    reader = easyocr.Reader(["ko", "en"], gpu=torch.cuda.is_available(), detector=False, verbose=False)
    out, start = {}, time.time()
    for k, r in enumerate(recs):
        want = plain(r["label"])
        if not want:
            continue
        img = np.array(picture(to_points(r["strokes"]), height=96, pad=16, width=5).convert("L"))
        got = plain("".join(reader.recognize(img, detail=0)))
        out[r["id"]] = [got, distance(got, want) / len(want)]
        if (k + 1) % 2000 == 0:
            print(f"{k + 1}/{len(recs)} words, {time.time() - start:.0f} s", flush=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    err = np.array([v[1] for v in out.values()])
    print(f"{len(out)} words in {time.time() - start:.0f} s; mean jamo error {err.mean():.1%}; "
          + ", ".join(f"<= {q}: {(err <= q).mean():.0%}" for q in (0, 0.25, 0.5, 0.75)))


CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"


def initials_read(label, got):
    """For each syllable of the word, (its initial consonant, the initial the reader saw there), where the reading lines up with it."""
    import difflib
    initial = lambda c: CHO[(ord(c) - 0xAC00) // 588] if "가" <= c <= "힣" else None
    want, seen = [c for c in label if c.isalnum()], list(unicodedata.normalize("NFC", got))
    out = []
    for tag, a0, a1, b0, b1 in difflib.SequenceMatcher(a=want, b=seen, autojunk=False).get_opcodes():
        if tag == "equal" or (tag == "replace" and a1 - a0 == b1 - b0):
            out += [(initial(want[i]), initial(seen[b0 + i - a0])) for i in range(a0, a1)]
    return out


def keep(args):
    scores = json.load(open(args.scores, encoding="utf-8"))
    recs = read_strokes(args.src)
    good = lambda r: r["id"] in scores and scores[r["id"]][1] <= args.max_error
    misread = lambda r: any(w in args.misread and g != w for w, g in initials_read(r["label"], scores[r["id"]][0]))
    clear = lambda r: any(w in args.clear and g == w for w, g in initials_read(r["label"], scores[r["id"]][0]))
    kept = [{**r, "id": r["id"] + args.tag} for r in recs if good(r) and not (args.misread and misread(r)) and (not args.clear or clear(r))]
    save_strokes(kept, args.out)
    print(f"kept {len(kept)} of {len(recs)} words with jamo error <= {args.max_error}"
          + (f", no {args.misread} read as another letter" if args.misread else "")
          + (f", some {args.clear} read right" if args.clear else "") + f": {args.out}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--src", default="data/korean2.hand.parquet")
    s.add_argument("--out", default="data/korean2.ocr.json")
    s.add_argument("--limit", type=int, default=0)
    k = sub.add_parser("keep")
    k.add_argument("--src", default="data/korean2.hand.parquet")
    k.add_argument("--scores", default="data/korean2.ocr.json")
    k.add_argument("--max_error", type=float, default=0.5)
    k.add_argument("--out", default="data/korean3.hand.parquet")
    k.add_argument("--tag", default="", help="appended to every id, for a copy trained beside the full data (ids must differ)")
    k.add_argument("--misread", default="", help="initial consonants, e.g. ㅈ: leave out words where the reader saw one as another letter")
    k.add_argument("--clear", default="", help="initial consonants: keep only words where the reader saw one of them right")
    args = p.parse_args()
    {"score": score, "keep": keep}[args.cmd](args)


if __name__ == "__main__":
    main()
