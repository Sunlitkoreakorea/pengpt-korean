"""Keep the words of the writer's own ink that a Korean OCR reader can read, so a model trained on them writes more legibly.

python -m tools.neat score --src data/korean2.hand.parquet --out data/korean2.ocr.json
python -m tools.neat keep --src data/korean2.hand.parquet --scores data/korean2.ocr.json --max_error 0.5 --out data/korean3.hand.parquet
python -m tools.neat keep --max_error 0.25 --tag /clear --out data/korean2.clear.hand.parquet   # a second copy of the clearest words
python -m tools.neat keep --misread ㅈ --out data/korean4.hand.parquet                              # and no ㅈ that reads as ㄱ
python -m tools.neat keep --misread ㅈ --clear ㅈ --tag /jieut --out data/korean4.jieut.hand.parquet  # a second copy of clear ㅈ
python -m tools.neat clear      # data/korean6.hand.parquet with a writer ko_clear, and data/korean6.fixj.hand.parquet (ko18)

The writer runs some letters together when writing fast: in 족, 가족, 민족 the ㅈ comes out as a ㄱ with a tick and the word reads as
즉 or 곡. A model trained on that ink learns the habit with the rest. EasyOCR reads every word (score) as tools/korean.py legible does,
and keep writes the words whose jamo error is at most --max_error, so that what the model learns most of is the writer at their
clearest. The scores are kept so the cut can be moved without reading the words again.

clear gives the words the reader reads without a single slip a writer of their own, ko_clear, so that the model learns what sets
the writer's clearest words apart and a style can be moved that way (tools/pack.py --toward ko_clear:1.5): the letters get clearer
and the hand stays the writer's, unlike mixing in the print hands. A word with ㅈ over a flat vowel (조, 주, 즈, ...) stays ko, as
the writer writes that ㅈ as a ㄱ with a dash at its top right even when the reader gets it. In its place, where a word starts with
such a ㅈ written as 7 and a dash, the dash is redrawn as the leg of a ㅈ, down and right from the middle of the 7's slant, and
the word joins ko_clear as a second copy (tagged /fixj; the ink of every other stroke is the writer's).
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


FLAT_VOWELS = "ᅩᅮᅳᅭᅲᅪᅫᅬᅯᅰᅱᅴ"


def flat_jieut(text):
    """Whether the text holds a ㅈ or ㅉ over a flat vowel."""
    return any("가" <= c <= "힣" and unicodedata.normalize("NFD", c)[0] in "ᄌᄍ" and unicodedata.normalize("NFD", c)[1] in FLAT_VOWELS
               for c in text)


def fix_jieut(strokes):
    """The strokes of a word starting with ㅈ over a flat vowel with the second stroke redrawn as a leg going down and right from
    the middle of the first stroke's slant, or None when the first two strokes do not look like a 7 and a dash."""
    if len(strokes) < 3:
        return None
    s0, s1 = np.asarray(strokes[0], float), np.asarray(strokes[1], float)
    if len(s0) < 4 or len(s1) < 2:
        return None
    h = max(np.ptp(s0[:, 1]), 1e-6)
    c = int(np.argmax(s0[:, 0] - 0.3 * s0[:, 1]))  # the corner of the 7: right, and high
    if len(s0) - c < 3:
        return None
    low = c + int(np.argmax(s0[c:, 1] - 0.5 * s0[c:, 0]))  # the foot of its slant
    slant = s0[low] - s0[c]
    if not (slant[1] > 0.5 * h and slant[0] < 0) or np.linalg.norm(s1[0] - s0[c]) > 0.8 * h:
        return None
    path = s0[c:low + 1]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    start = np.array([np.interp(0.45 * arc[-1], arc, path[:, k]) for k in range(2)])
    length, angle = 0.5 * np.linalg.norm(slant), np.radians(np.random.default_rng(len(s0)).uniform(35, 50))
    t = np.linspace(0, 1, max(int(round(length / 0.01)) + 1, 3))[:, None]
    end = start + length * np.array([np.cos(angle), np.sin(angle)])
    bow = np.array([-(end - start)[1], (end - start)[0]]) * 0.08 * np.sin(np.pi * t)  # a slight curve, as people draw
    return [s0, start + t * (end - start) + bow] + [np.asarray(s, float) for s in strokes[2:]]


def clear(args):
    scores = json.load(open(args.scores, encoding="utf-8"))
    recs = read_strokes(args.src)
    main = [{**r, "writer": "ko_clear" if scores[r["id"]][1] == 0 and not flat_jieut(r["label"]) else "ko"} for r in recs]
    fixed = []
    for r in recs:
        if flat_jieut(r["label"][:1]) and unicodedata.normalize("NFD", r["label"][0])[0] == "ᄌ" \
                and scores[r["id"]][1] <= args.max_error and not flat_jieut(r["label"][1:]):
            f = fix_jieut(r["strokes"])
            if f is not None:
                fixed.append({**r, "id": r["id"] + "/fixj", "writer": "ko_clear", "strokes": f})
    save_strokes(main, args.out)
    save_strokes(fixed, args.out.replace(".hand.parquet", ".fixj.hand.parquet"))
    print(f"{sum(r['writer'] == 'ko_clear' for r in main)} of {len(main)} words as ko_clear: {args.out}; "
          f"{len(fixed)} words with ㅈ redrawn: {args.out.replace('.hand.parquet', '.fixj.hand.parquet')}")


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
    c = sub.add_parser("clear")
    c.add_argument("--src", default="data/korean3.hand.parquet")
    c.add_argument("--scores", default="data/korean2.ocr.json")
    c.add_argument("--max_error", type=float, default=0.5, help="words with ㅈ redrawn: at most this jamo error as read")
    c.add_argument("--out", default="data/korean6.hand.parquet")
    args = p.parse_args()
    {"score": score, "keep": keep, "clear": clear}[args.cmd](args)


if __name__ == "__main__":
    main()
