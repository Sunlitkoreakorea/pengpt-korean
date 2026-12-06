"""Hangul written in print by rule: every jamo drawn with the standard stroke order and direction (horizontal strokes left to right,
vertical ones top to bottom, the first consonant, then the vowel, then the last consonant), set in the box of its syllable by the
vowel's shape, with a hand's unevenness added. It writes all 11,172 syllables, so a model trained on it with the real writers sees
every way the letters combine, which the real data (1,534 syllables) does not show.

python -m tools.hangul_print --out data/print.hand.parquet          # words of the Korean data and words of random syllables
python -m tools.hangul_print --look out/print.png                   # a figure, each stroke a colour of its own
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from strokes import save_strokes  # noqa: E402

HEIGHT, SPACING = 0.20, 0.01
CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = "ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"


def ring(cx, cy, rx, ry, n=24):
    """An ㅇ: from the top, round to the left (anticlockwise as seen), back to the top."""
    t = np.linspace(0, 2 * np.pi, n)
    return list(zip(cx - rx * np.sin(t), cy - ry * np.cos(t)))


# Each letter in a unit box, x to the right and y down, as its strokes in the order they are written, each from where the pen goes down.
SINGLE = {
    "ㄱ": [[(0.1, 0.15), (0.85, 0.15), (0.8, 0.5), (0.65, 0.9)]],
    "ㄴ": [[(0.15, 0.1), (0.15, 0.85), (0.9, 0.85)]],
    "ㄷ": [[(0.15, 0.15), (0.85, 0.15)], [(0.15, 0.15), (0.15, 0.85), (0.9, 0.85)]],
    "ㄹ": [[(0.15, 0.1), (0.85, 0.1), (0.85, 0.47)], [(0.15, 0.47), (0.85, 0.47)], [(0.15, 0.47), (0.15, 0.88), (0.9, 0.88)]],
    "ㅁ": [[(0.15, 0.15), (0.15, 0.85)], [(0.15, 0.15), (0.85, 0.15), (0.85, 0.85)], [(0.15, 0.85), (0.85, 0.85)]],
    "ㅂ": [[(0.15, 0.1), (0.15, 0.88)], [(0.85, 0.1), (0.85, 0.88)], [(0.15, 0.48), (0.85, 0.48)], [(0.15, 0.88), (0.85, 0.88)]],
    "ㅅ": [[(0.5, 0.1), (0.3, 0.6), (0.08, 0.9)], [(0.42, 0.42), (0.65, 0.7), (0.92, 0.9)]],
    "ㅇ": [ring(0.5, 0.5, 0.4, 0.4)],
    "ㅈ": [[(0.1, 0.15), (0.85, 0.15), (0.5, 0.55), (0.12, 0.9)], [(0.5, 0.5), (0.7, 0.72), (0.92, 0.9)]],
    "ㅊ": [[(0.45, 0.0), (0.55, 0.12)], [(0.1, 0.28), (0.85, 0.28), (0.5, 0.62), (0.12, 0.92)], [(0.5, 0.58), (0.7, 0.77), (0.92, 0.92)]],
    "ㅋ": [[(0.1, 0.15), (0.85, 0.15), (0.8, 0.5), (0.65, 0.9)], [(0.1, 0.5), (0.8, 0.5)]],
    "ㅌ": [[(0.15, 0.12), (0.85, 0.12)], [(0.15, 0.48), (0.8, 0.48)], [(0.15, 0.12), (0.15, 0.88), (0.9, 0.88)]],
    "ㅍ": [[(0.08, 0.15), (0.92, 0.15)], [(0.33, 0.15), (0.3, 0.85)], [(0.67, 0.15), (0.7, 0.85)], [(0.05, 0.85), (0.95, 0.85)]],
    "ㅎ": [[(0.42, 0.0), (0.58, 0.1)], [(0.1, 0.24), (0.9, 0.24)], ring(0.5, 0.64, 0.3, 0.28)],
}
PAIRS = {"ㄲ": "ㄱㄱ", "ㄸ": "ㄷㄷ", "ㅃ": "ㅂㅂ", "ㅆ": "ㅅㅅ", "ㅉ": "ㅈㅈ", "ㄳ": "ㄱㅅ", "ㄵ": "ㄴㅈ", "ㄶ": "ㄴㅎ", "ㄺ": "ㄹㄱ",
         "ㄻ": "ㄹㅁ", "ㄼ": "ㄹㅂ", "ㄽ": "ㄹㅅ", "ㄾ": "ㄹㅌ", "ㄿ": "ㄹㅍ", "ㅀ": "ㄹㅎ", "ㅄ": "ㅂㅅ"}

# Vowels: the part that stands up (written in a tall box to the right) and the part that lies down (a wide box below).
TALL = {
    "ㅏ": [[(0.4, 0.0), (0.4, 1.0)], [(0.4, 0.45), (0.9, 0.45)]],
    "ㅐ": [[(0.25, 0.05), (0.25, 0.95)], [(0.25, 0.45), (0.6, 0.45)], [(0.75, 0.0), (0.75, 1.0)]],
    "ㅑ": [[(0.4, 0.0), (0.4, 1.0)], [(0.4, 0.33), (0.9, 0.33)], [(0.4, 0.62), (0.9, 0.62)]],
    "ㅒ": [[(0.25, 0.05), (0.25, 0.95)], [(0.25, 0.33), (0.6, 0.33)], [(0.25, 0.62), (0.6, 0.62)], [(0.75, 0.0), (0.75, 1.0)]],
    "ㅓ": [[(0.1, 0.45), (0.6, 0.45)], [(0.6, 0.0), (0.6, 1.0)]],
    "ㅔ": [[(0.05, 0.45), (0.4, 0.45)], [(0.4, 0.05), (0.4, 0.95)], [(0.75, 0.0), (0.75, 1.0)]],
    "ㅕ": [[(0.1, 0.33), (0.6, 0.33)], [(0.1, 0.62), (0.6, 0.62)], [(0.6, 0.0), (0.6, 1.0)]],
    "ㅖ": [[(0.05, 0.33), (0.4, 0.33)], [(0.05, 0.62), (0.4, 0.62)], [(0.4, 0.05), (0.4, 0.95)], [(0.75, 0.0), (0.75, 1.0)]],
    "ㅣ": [[(0.5, 0.0), (0.5, 1.0)]],
}
FLAT = {
    "ㅗ": [[(0.5, 0.1), (0.5, 0.55)], [(0.0, 0.6), (1.0, 0.6)]],
    "ㅛ": [[(0.35, 0.1), (0.35, 0.55)], [(0.65, 0.1), (0.65, 0.55)], [(0.0, 0.6), (1.0, 0.6)]],
    "ㅜ": [[(0.0, 0.35), (1.0, 0.35)], [(0.5, 0.4), (0.5, 0.9)]],
    "ㅠ": [[(0.0, 0.35), (1.0, 0.35)], [(0.35, 0.4), (0.32, 0.9)], [(0.65, 0.4), (0.68, 0.9)]],
    "ㅡ": [[(0.0, 0.5), (1.0, 0.5)]],
}
BOTH = {"ㅘ": "ㅗㅏ", "ㅙ": "ㅗㅐ", "ㅚ": "ㅗㅣ", "ㅝ": "ㅜㅓ", "ㅞ": "ㅜㅔ", "ㅟ": "ㅜㅣ", "ㅢ": "ㅡㅣ"}

# Where each part goes in the syllable's box (x0, y0, x1, y1), by the vowel's shape and whether there is a last consonant.
BOXES = {
    ("tall", False): dict(first=(0.02, 0.12, 0.55, 0.88), tall=(0.55, 0.0, 0.95, 1.0)),
    ("tall", True): dict(first=(0.02, 0.04, 0.55, 0.5), tall=(0.55, 0.0, 0.95, 0.6), last=(0.15, 0.62, 0.85, 1.0)),
    ("flat", False): dict(first=(0.2, 0.0, 0.8, 0.48), flat=(0.0, 0.45, 1.0, 1.0)),
    ("flat", True): dict(first=(0.25, 0.0, 0.75, 0.32), flat=(0.0, 0.3, 1.0, 0.62), last=(0.2, 0.64, 0.8, 1.0)),
    ("both", False): dict(first=(0.05, 0.0, 0.55, 0.45), flat=(0.0, 0.4, 0.68, 0.95), tall=(0.65, 0.0, 0.98, 1.0)),
    ("both", True): dict(first=(0.05, 0.0, 0.5, 0.3), flat=(0.0, 0.28, 0.65, 0.6), tall=(0.62, 0.0, 0.98, 0.64), last=(0.15, 0.66, 0.85, 1.0)),
}


VARIANTS = {
    "ㄹ": [[(0.15, 0.1), (0.85, 0.1), (0.85, 0.47), (0.15, 0.47), (0.15, 0.88), (0.9, 0.88)]],
    "ㅁ": [[(0.15, 0.15), (0.15, 0.85)], [(0.15, 0.15), (0.85, 0.15), (0.85, 0.85), (0.15, 0.85)]],
    "ㅂ": [[(0.15, 0.1), (0.15, 0.88), (0.85, 0.88), (0.85, 0.1)], [(0.15, 0.48), (0.85, 0.48)]],
    "ㅈ": [[(0.12, 0.15), (0.85, 0.15)], [(0.5, 0.15), (0.3, 0.6), (0.1, 0.9)], [(0.5, 0.5), (0.7, 0.72), (0.92, 0.9)]],
    "ㅎ": [[(0.25, 0.08), (0.75, 0.08)], [(0.1, 0.24), (0.9, 0.24)], ring(0.5, 0.64, 0.3, 0.28)],
}


def consonant(c, forms=SINGLE):
    """The strokes of a consonant as groups, one group for each letter it is made of."""
    if c in forms:
        return [forms[c]]
    a, b = PAIRS[c]
    return [[[(0.02 + 0.5 * x, y) for x, y in s] for s in forms[a]], [[(0.48 + 0.5 * x, y) for x, y in s] for s in forms[b]]]


def place(groups, box):
    x0, y0, x1, y1 = box
    return [[[(x0 + (x1 - x0) * x, y0 + (y1 - y0) * y) for x, y in s] for s in g] for g in groups]


def shrink(box, by):
    """A box made by times smaller (or larger) about its centre."""
    x0, y0, x1, y1 = box
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * by / 2, (y1 - y0) * by / 2
    return cx - w, cy - h, cx + w, cy + h


def syllable(c, forms=SINGLE, first_size=1.0, last_size=1.0):
    """The strokes of one character in a 1 x 1 box in writing order, as groups (one for each jamo); None for a character this hand
    cannot write."""
    i = ord(c) - 0xAC00
    if 0 <= i < 11172:
        first, vowel, last = CHO[i // 588], JUNG[i // 28 % 21], (" " + JONG)[i % 28].strip()
        shape = "tall" if vowel in TALL else "flat" if vowel in FLAT else "both"
        box = BOXES[shape, bool(last)]
        out = place(consonant(first, forms), shrink(box["first"], first_size))
        flat, tall = (BOTH[vowel] if shape == "both" else (vowel if shape == "flat" else "", vowel if shape == "tall" else ""))
        if flat:
            out += place([FLAT[flat]], box["flat"])
        if tall:
            out += place([TALL[tall]], box["tall"])
        if last:
            out += place(consonant(last, forms), shrink(box["last"], last_size))
        return out
    if c in SINGLE or c in PAIRS:
        return place(consonant(c, forms), (0.1, 0.25, 0.8, 0.95))
    if c in TALL:
        return place([TALL[c]], (0.2, 0.1, 0.6, 1.0))
    if c in FLAT:
        return place([FLAT[c]], (0.05, 0.3, 0.85, 0.9))
    if c in BOTH:
        return place([FLAT[BOTH[c][0]]], (0.0, 0.3, 0.6, 0.9)) + place([TALL[BOTH[c][1]]], (0.55, 0.1, 0.9, 1.0))
    mark = {".": [[(0.1, 0.92), (0.14, 0.97)]], ",": [[(0.14, 0.9), (0.08, 1.08)]],
            "?": [[(0.1, 0.25), (0.25, 0.1), (0.45, 0.2), (0.42, 0.42), (0.28, 0.6), (0.28, 0.75)], [(0.27, 0.92), (0.3, 0.97)]],
            "!": [[(0.2, 0.1), (0.2, 0.75)], [(0.2, 0.92), (0.22, 0.97)]]}.get(c)
    return None if mark is None else [mark]


def advance(c):
    return 0.25 if c in ".," else 0.5 if c in "?!" else 1.0


def resample(points, step):
    p = np.asarray(points, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if d[-1] < step:
        return p[[0, -1]] if len(p) > 1 else np.repeat(p, 2, 0)
    t = np.linspace(0, d[-1], max(2, int(np.ceil(d[-1] / step)) + 1))
    return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]


def chaikin(p, times):
    for _ in range(times):
        if len(p) < 3:
            break
        q = np.empty((2 * len(p) - 2, 2))
        q[0::2], q[1::2] = 0.75 * p[:-1] + 0.25 * p[1:], 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.vstack([p[:1], q[1:-1], p[-1:]])
    return p


class Hand:
    """One rule-made hand, drawn once from seed: how slanted, wide, shaky, curved and spaced it writes, the forms it gives some letters,
    how big its first and last consonants are, and how often it runs on from one stroke of a letter to the next without lifting."""

    def __init__(self, seed):
        r = np.random.default_rng(seed)
        self.slant, self.wide, self.gap = r.normal(0.06, 0.07), r.uniform(0.8, 1.04), r.uniform(0.02, 0.1)
        self.shake, self.wobble, self.tilt = r.uniform(0.012, 0.04), r.uniform(0.004, 0.015), r.uniform(1.0, 4.0)
        self.bow, self.round, self.link = r.uniform(0.0, 0.05), int(r.integers(0, 3)), r.choice([0.0, 0.0, r.uniform(0.1, 0.5)])
        self.first_size, self.last_size = r.uniform(0.85, 1.1), r.uniform(0.8, 1.1)
        self.forms = {**SINGLE, **{c: v for c, v in VARIANTS.items() if r.random() < 0.4}}

    def stroke(self, s, rng):
        p = np.asarray(s, float)
        if len(p) > 8:
            mid = p.mean(0)
            return chaikin(mid + (p - mid) * rng.uniform(0.85, 1.1, 2) + rng.normal(0, self.shake, 2), 0)
        p = chaikin(p + rng.normal(0, self.shake, (len(p), 2)), self.round)
        p = resample(p, 0.02)
        t = np.linspace(0, 1, len(p))
        d = np.gradient(p, axis=0)
        n = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        return p + n * (rng.normal(0, self.bow) * np.sin(np.pi * t))[:, None]

    def word(self, text, rng):
        """The strokes of one word, a syllable 1 tall, resting on y = 1; None if a character cannot be written."""
        out, x = [], 0.0
        slant = self.slant + rng.normal(0, 0.02)
        for c in text:
            got = syllable(c, self.forms, self.first_size, self.last_size)
            if got is None:
                return None
            scale, angle = rng.uniform(0.9, 1.06), np.radians(rng.normal(0, self.tilt))
            rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            dy = rng.normal(0, 0.03)
            for group in got:
                strokes = [self.stroke(s, rng) for s in group]
                joined = [strokes[0]]
                for q in strokes[1:]:
                    if np.hypot(*(q[0] - joined[-1][-1])) < 0.6 and rng.random() < self.link:
                        joined[-1] = np.vstack([joined[-1], q])
                    else:
                        joined.append(q)
                for p in joined:
                    p = resample(p, 0.02)
                    k = np.linspace(0, 1, len(p))[:, None]
                    p = p + self.wobble * np.sin(2 * np.pi * (k * rng.uniform(0.5, 1.5) + rng.random(2)))
                    p = (p - 0.5) @ rot.T * scale + 0.5
                    p[:, 0] = x + p[:, 0] * self.wide * advance(c) - slant * (p[:, 1] - 1)
                    p[:, 1] = p[:, 1] + dy
                    out.append(p)
            x += self.wide * advance(c) + self.gap * rng.uniform(0.5, 1.5)
        return out


def frame(parts):
    pts = np.concatenate(parts)
    lo, bottom = pts[:, 0].min(), np.quantile(pts[:, 1], 0.97)
    return [resample((s - [lo, bottom]) * HEIGHT, SPACING) for s in parts]


def words_to_write(n_random, seed, src="data/korean.hand.parquet"):
    """The words of the Korean data, once each, and n_random words of one to four syllables drawn evenly from all 11,172."""
    import pyarrow.parquet as pq
    real = sorted(set(pq.read_table(src, columns=["label"]).column("label").to_pylist()))
    rng = np.random.default_rng(seed)
    made = ["".join(chr(0xAC00 + int(i)) for i in rng.integers(0, 11172, rng.integers(1, 5))) for _ in range(n_random)]
    return real + made


def build(args):
    words = words_to_write(args.random, args.seed, args.src)
    hands = [Hand(args.seed + k) for k in range(args.hands)]
    rng, out, skipped = np.random.default_rng(args.seed), [], 0
    order = rng.permutation(len(words))
    for n, j in enumerate(order):
        k = n % args.hands
        got = hands[k].word(words[j], rng)
        if got is None:
            skipped += 1
            continue
        out.append({"id": f"print/{k}/{n}", "label": words[j], "writer": f"print{k}", "strokes": frame(got)})
    save_strokes(out, args.out)
    print(f"{args.out}: {len(out)} words by {args.hands} hands, {skipped} skipped (a character it cannot write)")


def look(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from korean import font
    font()
    texts = args.text.split("|")
    rng = np.random.default_rng(args.seed)
    fig, axes = plt.subplots(len(texts), 1, figsize=(10, 0.9 * len(texts)), squeeze=False)
    colors = plt.cm.tab10.colors
    for ax, text, k in zip(axes[:, 0], texts, range(len(texts))):
        x = 0.0
        for w in text.split():
            parts = frame(Hand(args.seed + k % args.hands).word(w, rng))
            for i, s in enumerate(parts):
                ax.plot(s[:, 0] + x, -s[:, 1], color=colors[i % 10], lw=1.2)
            x += max(s[:, 0].max() for s in parts) + 0.08
        ax.set_title(f"{text}   (print{k % args.hands})", fontsize=8, loc="left")
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.look, dpi=130)
    print(args.look)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/print.hand.parquet")
    p.add_argument("--random", type=int, default=20000, help="words of random syllables, besides the words of the Korean data")
    p.add_argument("--src", default="data/korean2.hand.parquet", help="the real words to write besides random ones")
    p.add_argument("--hands", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--look", default="", help="draw --text to this figure instead of building the data")
    p.add_argument("--text", default="있다 없다 읎 었 있 윆 읶|밖 겪다 섞어 깎|쌍시옷 했었다 있었지|뷁휅쉥홝웕웱|하늘을 우러러 한 점 부끄럼이 없기를|꽃밭 닭볶음 앉았다 읊었다")
    args = p.parse_args()
    (look if args.look else build)(args)


if __name__ == "__main__":
    main()
