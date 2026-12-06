"""Cut the Korean lines into words again, letting a trained model choose among the likely cuts.

python -m tools.realign --checkpoint out/ko8/last.pt --out data/korean2.hand.parquet

tools/korean.py cuts a line at the gaps that are both wide and where the letter counts of its words put them, and drops a line when
another choice of gaps scores nearly as well (a quarter of the lines). Here each line gets those candidate cuts: the best one and,
for every space, the best cut that does not use the gap chosen for it. A model trained on the first cuts scores every word of every
candidate (its loss for the strokes given the word's text, in the writer's hand), and the line is cut where the summed loss is
lowest, if that beats the runner-up by --margin nats. Lines that held a test word of the first data are left out entirely, so that
tools/korean.py legible still scores words no model trained on these has seen.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from strokes import save_strokes, to_points  # noqa: E402
from tools.korean import (LAMBDA, MIN_GAP, SPACE, WRITER, best_path, clean, frame, gaps_of, lines,  # noqa: E402
                          weight)


def candidates(text, strokes):
    """Ways to cut the line into its words, as lists of (word, strokes), with the height of the line; the first is the one
    tools/korean.py would choose."""
    words = text.split()
    n = len(words)
    strokes = clean(strokes) if strokes else strokes
    if not n or not strokes:
        return [], 0.0
    pts = np.concatenate(strokes)
    height = np.quantile(pts[:, 1], 0.98) - np.quantile(pts[:, 1], 0.02)
    if not height > 0:
        return [], 0.0
    box, pos, size = gaps_of(strokes, height)
    if n == 1:
        return ([[(words[0], strokes)]] if not len(size) or size.max() < 0.45 else []), height
    if len(size) < n - 1:
        return [], height
    w = np.array([weight(x) for x in words])
    lo, hi = box[:, 0].min(), box[:, 1].max()
    c = (hi - lo) / (w.sum() + SPACE * (n - 1))
    expect = lo + c * (np.cumsum(w)[:-1] + SPACE * (np.arange(n - 1) + 0.5))
    score = np.log(np.maximum(size, 0.02))[None] - LAMBDA * ((pos[None] - expect[:, None]) / c) ** 2
    paths = [best_path(score)[1]]
    for k, j in enumerate(paths[0]):
        other = score.copy()
        other[k, j] = -np.inf
        total, path = best_path(other)
        if np.isfinite(total):
            paths.append(path)
    out, seen = [], set()
    for path in paths:
        if tuple(path) in seen or size[path].min() < MIN_GAP * 0.5:
            continue
        seen.add(tuple(path))
        which = np.searchsorted(pos[path], box.mean(1))
        parts = [[s for s, k in zip(strokes, which) if k == i] for i in range(n)]
        if all(parts):
            out.append(list(zip(words, parts)))
    return out, height


class Scorer:
    """The model's loss, in nats, for the strokes of a word given its text, in one writer's hand."""

    def __init__(self, checkpoint, writer):
        import torch
        import pengpt as P
        self.torch, self.P = torch, P
        self.device = P.resolve_device("auto")
        self.model, self.data, self.cfg, self.ckpt = P.load_for_sampling(checkpoint, self.device)
        self.model.eval()
        self.source = P.source_id(self.data, writer)

    def __call__(self, words):
        torch, data, st = self.torch, self.data, self.data.stroke_tok
        out = []
        for a in range(0, len(words), 128):
            chunk = words[a:a + 128]
            items = []
            for text, strokes in chunk:
                tokens = np.asarray(st.encode_word(to_points(strokes)), dtype=np.int64)
                items.append(data.make_item(tokens, data.encode_text(text), self.source))
            x, c, y, s = (torch.stack(t).to(self.device) for t in zip(*items))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
                logits, _ = self.model(x, c, source=s)
            lp = torch.log_softmax(logits.float(), -1)
            mask = y != self.P.IGNORE_INDEX
            nll = -lp.gather(-1, y.clamp(min=0)[..., None])[..., 0] * mask
            out += nll.sum(1).tolist()
        return out


def held_out_lines(checkpoint, src):
    """The lines that hold a test word of the first data, as tools/korean.py legible draws them."""
    import pyarrow.parquet as pq
    import pengpt as P
    ckpt = P.read_checkpoint(checkpoint)
    test = P.create_datasets(P.restore({**ckpt["data_config"], "dataset": src}), merges=ckpt["merges"], sources=ckpt["sources"])[1]
    ids = pq.read_table(src, columns=["id"]).column("id").to_pylist()
    return {ids[i].split("/")[1] for i in test.indices}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="out/ko8/last.pt")
    p.add_argument("--src", default="data/raw_ko/recordings.parquet")
    p.add_argument("--first", default="data/korean.hand.parquet", help="the words of tools/korean.py, whose test words stay out")
    p.add_argument("--out", default="data/korean2.hand.parquet")
    p.add_argument("--margin", type=float, default=3.0, help="nats the chosen cut must beat the runner-up by")
    p.add_argument("--worst", type=float, default=0.98, help="drop lines whose loss per word is above this quantile of all")
    args = p.parse_args()
    held = held_out_lines(args.checkpoint, args.first)
    print(f"{len(held)} lines hold test words and are left out")
    score = Scorer(args.checkpoint, WRITER)
    lines_, flat, owner = [], [], []
    for rid, text, strokes in lines(args.src):
        if str(rid) in held:
            continue
        cands, height = candidates(text, strokes)
        if not cands:
            continue
        framed = [[(word, frame(parts, height)) for word, parts in cand] for cand in cands]
        lines_.append((rid, framed))
        for k, cand in enumerate(framed):
            for word, st in cand:
                flat.append((word, st))
                owner.append((len(lines_) - 1, k))
    print(f"scoring {len(flat)} words of {sum(len(f) for _, f in lines_)} cuts of {len(lines_)} lines", flush=True)
    nll = score(flat)
    totals = [np.zeros(len(f)) for _, f in lines_]
    for (i, k), v in zip(owner, nll):
        totals[i][k] += v
    per_word = np.array([t.min() / len(f[0]) for t, (_, f) in zip(totals, lines_)])
    cap = np.quantile(per_word, args.worst)
    out, why = [], {"kept as first cut": 0, "kept, cut moved": 0, "unclear": 0, "too unlikely": 0}
    for (rid, framed), t, pw in zip(lines_, totals, per_word):
        order = np.argsort(t)
        if len(t) > 1 and t[order[1]] - t[order[0]] < args.margin:
            why["unclear"] += 1
            continue
        if pw > cap:
            why["too unlikely"] += 1
            continue
        why["kept as first cut" if order[0] == 0 else "kept, cut moved"] += 1
        for k, (word, st) in enumerate(framed[order[0]]):
            out.append({"id": f"ko/{rid}/{k}", "label": word, "writer": WRITER, "strokes": st})
    print(", ".join(f"{k} {v}" for k, v in why.items()) + f"; {len(out)} words")
    save_strokes(out, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
