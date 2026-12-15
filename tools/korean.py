"""Korean handwriting lines (Hugging Face jbaudanza/korean-handwriting-strokes, CC BY-SA 4.0) cut into words for PenGPT.

python -m tools.korean convert --src data/raw_ko/recordings.parquet --out data/korean.hand.parquet
python -m tools.korean look --src data/raw_ko/recordings.parquet --out out/korean_cuts.png

Each recording is one written line. The line is cut at its widest horizontal gaps between strokes, one gap for every space in
its text; a line whose gaps do not stand out clearly from the gaps inside its words is dropped. Each word is then set in the
handwriting frame of strokes.py: y down, resting on y = 0, a syllable about HEIGHT tall, points SPACING apart.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from strokes import save_strokes  # noqa: E402

HEIGHT, SPACING, WRITER = 0.20, 0.01, "ko"
SPACE, LAMBDA, MARGIN, MIN_GAP = 0.6, 1.5, 0.5, 0.12
MIN_SPACE = 0.07  # the narrowest gap words are set with, about a third of a syllable: the writer's narrowest run words together


def lines(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["recording_id", "text", "strokes"])
    ids, texts = t["recording_id"].to_pylist(), t["text"].to_pylist()
    strokes = t["strokes"].combine_chunks()
    offsets, inner = strokes.offsets.to_numpy(), strokes.values
    xs, ys = inner.field("x"), inner.field("y")
    xo, xv = xs.offsets.to_numpy(), xs.values.to_numpy(zero_copy_only=False)
    yv = ys.values.to_numpy(zero_copy_only=False)
    for k, (rid, text) in enumerate(zip(ids, texts)):
        out = []
        for s in range(offsets[k], offsets[k + 1]):
            a, b = xo[s], xo[s + 1]
            if b > a:
                out.append(np.c_[xv[a:b], yv[a:b]].astype(float))
        yield rid, text, out


def weight(word):
    return sum(1.0 if ("가" <= c <= "힣" or c.isalnum()) else 0.4 for c in word)


def clean(strokes):
    """Drop pen glitches: points far above or below the line, or far from the points before and after them."""
    pts = np.concatenate(strokes)
    a, b = np.quantile(pts[:, 1], [0.02, 0.98])
    h = b - a
    out = []
    for s in strokes:
        s = s[(s[:, 1] > a - h) & (s[:, 1] < b + h)]
        if len(s) > 2:
            jump = np.hypot(*np.diff(s, axis=0).T) > 0.5 * h
            lone = np.r_[jump[0], jump[1:] & jump[:-1], jump[-1]]
            s = s[~lone]
        if len(s):
            out.append(s)
    return out


def gaps_of(strokes, height):
    """Gaps between the x-extents of the strokes, as (positions, sizes / height), left to right."""
    box = np.array([[s[:, 0].min(), s[:, 0].max()] for s in strokes])
    order = np.argsort(box[:, 0], kind="stable")
    pos, size, right = [], [], box[order[0], 1]
    for i in order[1:]:
        if box[i, 0] > right:
            pos.append((box[i, 0] + right) / 2)
            size.append((box[i, 0] - right) / height)
        right = max(right, box[i, 1])
    return box, np.array(pos), np.array(size)


def best_path(score):
    """Increasing choice of one column per row that maximises the summed score."""
    n, m = score.shape
    best, back = score[0].copy(), np.zeros((n, m), int)
    for k in range(1, n):
        run, arg = np.full(m, -np.inf), np.zeros(m, int)
        for j in range(1, m):
            run[j], arg[j] = (run[j - 1], arg[j - 1]) if run[j - 1] >= best[j - 1] else (best[j - 1], j - 1)
        best, back[k] = score[k] + run, arg
    j = int(np.argmax(best))
    total, path = best[j], [j]
    for k in range(n - 1, 0, -1):
        j = back[k, j]
        path.append(j)
    return float(total), path[::-1]


def cut(text, strokes):
    """Strokes of each word of text, or None and why not.

    The spaces are the n - 1 gaps that are both wide and near where the letter counts of the words put them; a line is kept
    only if each chosen gap beats its best alternative by MARGIN (in log units of gap width)."""
    words = text.split()
    n = len(words)
    strokes = clean(strokes) if strokes else strokes
    if not n or not strokes:
        return None, "empty"
    pts = np.concatenate(strokes)
    height = np.quantile(pts[:, 1], 0.98) - np.quantile(pts[:, 1], 0.02)
    if not height > 0:
        return None, "flat"
    box, pos, size = gaps_of(strokes, height)
    if n == 1:
        if len(size) and size.max() >= 0.45:
            return None, "gap in a one-word line"
        return [(words[0], strokes)], height
    if len(size) < n - 1:
        return None, "too few gaps"
    w = np.array([weight(x) for x in words])
    lo, hi = box[:, 0].min(), box[:, 1].max()
    c = (hi - lo) / (w.sum() + SPACE * (n - 1))
    expect = lo + c * (np.cumsum(w)[:-1] + SPACE * (np.arange(n - 1) + 0.5))
    score = np.log(np.maximum(size, 0.02))[None] - LAMBDA * ((pos[None] - expect[:, None]) / c) ** 2
    total, path = best_path(score)
    for k, j in enumerate(path):
        other = score.copy()
        other[k, j] = -np.inf
        if total - best_path(other)[0] < MARGIN:
            return None, "spaces not clear"
    if size[path].min() < MIN_GAP:
        return None, "a space too narrow"
    cuts = pos[path]
    which = np.searchsorted(cuts, box.mean(1))
    parts = [[s for s, k in zip(strokes, which) if k == i] for i in range(n)]
    if any(not p for p in parts):
        return None, "empty word"
    return list(zip(words, parts)), height


def resample(s, step):
    if len(s) < 2:
        return s
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]
    if d[-1] == 0:
        return s[:1]
    t = np.linspace(0, d[-1], max(2, int(np.ceil(d[-1] / step)) + 1))
    return np.c_[np.interp(t, d, s[:, 0]), np.interp(t, d, s[:, 1])]


def frame(parts, height):
    scale = HEIGHT / height
    pts = np.concatenate(parts)
    lo, bottom = pts[:, 0].min(), np.quantile(pts[:, 1], 0.97)
    return [resample((s - [lo, bottom]) * scale, SPACING) for s in parts]


def records(src):
    out, why = [], {}
    for rid, text, strokes in lines(src):
        got, height = cut(text, strokes)
        if got is None:
            why[height] = why.get(height, 0) + 1
            continue
        for k, (word, parts) in enumerate(got):
            out.append({"id": f"ko/{rid}/{k}", "label": word, "writer": WRITER, "strokes": frame(parts, height)})
        why["kept"] = why.get("kept", 0) + 1
    return out, why


def rmpp_lines(root):
    """Written lines of rmpp-hwr-db (github.com/lorancecall/rmpp-hwr-db, CC BY 4.0): (id, writer, text, strokes), skipping grid rows
    and lines its own checks flagged."""
    import glob
    import json
    for path in sorted(glob.glob(os.path.join(root, "data", "*", "*", "*", "page-*.json"))):
        page = json.load(open(path, encoding="utf-8"))
        flagged = {q.get("id") for q in page.get("qc", [])}
        writer = "rm-" + page["writer"][:4]
        for item, given in zip(page["items"], page["assign"]):
            if item["kind"] != "line" or item["id"] in flagged or not item["text"].strip():
                continue
            strokes = [np.asarray(page["strokes"][i]["points"], float)[:, :2] for i in given["strokes"]]
            strokes = [st for st in strokes if len(st)]
            if strokes:
                yield f"{page['session']}/{page['page']}/{item['id']}", writer, item["text"], strokes


def rmpp(args):
    out, why = [], {}
    for rid, writer, text, strokes in rmpp_lines(args.src):
        got, height = cut(text, strokes)
        if got is None:
            why[height] = why.get(height, 0) + 1
            continue
        for k, (word, parts) in enumerate(got):
            out.append({"id": f"rm/{rid}/{k}", "label": word, "writer": writer, "strokes": frame(parts, height)})
        why["kept"] = why.get("kept", 0) + 1
    print(f"{why.get('kept', 0)} of {sum(why.values())} lines kept, {len(out)} words from {len({r['writer'] for r in out})} writers; dropped: "
          + ", ".join(f"{k} {v}" for k, v in why.items() if k != "kept"))
    save_strokes(out, args.out)
    print(args.out)


def convert(args):
    out, why = records(args.src)
    total = sum(why.values())
    print(f"{why.get('kept', 0)} of {total} lines kept, {len(out)} words; dropped: "
          + ", ".join(f"{k} {v}" for k, v in sorted(why.items(), key=lambda kv: -kv[1]) if k != "kept"))
    save_strokes(out, args.out)
    print(args.out)


def layout_stats(args):
    """How the writer lays words along a line, in the units of the ink: gaps between words (quantiles), the tilt of a line and how far
    each word's baseline strays from it, no gap narrower than MIN_SPACE. Saved as JSON for tools/pack.py --layout, so that pen.py and the page set words like the writer."""
    import json
    gaps, strays, slopes = [], [], []
    for rid, text, strokes in lines(args.src):
        got, height = cut(text, strokes)
        if got is None or len(got) < 3:
            continue
        ws = [np.concatenate(p) * (HEIGHT / height) for _, p in got]
        xs = np.array([(w[:, 0].min() + w[:, 0].max()) / 2 for w in ws])
        bs = np.array([np.quantile(w[:, 1], 0.97) for w in ws])
        A = np.c_[xs, np.ones_like(xs)]
        coef = np.linalg.lstsq(A, bs, rcond=None)[0]
        slopes.append(coef[0])
        strays += list(bs - A @ coef)
        gaps += [b[:, 0].min() - a[:, 0].max() for a, b in zip(ws, ws[1:])]
    q = np.linspace(0, 1, 11)
    stats = {"gaps": [round(float(max(v, MIN_SPACE)), 4) for v in np.quantile(gaps, q)], "baseline_sd": round(float(np.std(strays)), 4),
             "slope_sd": round(float(np.std(slopes)), 4), "slope_mean": round(float(np.mean(slopes)), 4), "space": round(float(np.median(gaps)), 4)}
    json.dump(stats, open(args.out, "w"), indent=1)
    print(stats, "->", args.out)


def human_layout(words, stats, rng, line_width=8.0, line_height=0.55):
    """Words along lines as the writer sets them: each line tilted a little, each baseline astray, gaps drawn from the writer's."""
    placed, x, y, tilt = [], 0.0, 0.0, rng.normal(stats["slope_mean"], stats["slope_sd"])
    for p in words:
        if not len(p):
            continue
        p = np.asarray(p, float) - [np.asarray(p)[:, 0].min(), 0, 0]
        if x > 0 and x + p[:, 0].max() > line_width:
            x, y, tilt = 0.0, y + line_height, rng.normal(stats["slope_mean"], stats["slope_sd"])
        dy = tilt * (x + p[:, 0].max() / 2) + rng.normal(0, stats["baseline_sd"])
        placed.append(p + [x, y + dy, 0])
        x += p[:, 0].max() + float(np.interp(rng.random(), np.linspace(0, 1, len(stats["gaps"])), stats["gaps"]))
    return placed


def legible(args):
    """How often a Korean OCR reader (EasyOCR) reads each held-out test word right, written by each checkpoint and in the writer's own
    ink, as an error rate over jamo (Hangul split into its letters), Latin letters and digits. The real ink sets what the reader can do at best."""
    import torch
    import easyocr
    import pengpt as P
    from strokes import to_points
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from legible import distance, picture
    import unicodedata
    plain = lambda t: unicodedata.normalize("NFD", "".join(c for c in t if c.isalnum()))
    reader = easyocr.Reader(["ko", "en"], gpu=torch.cuda.is_available(), detector=False, verbose=False)
    read = lambda pts: ["".join(reader.recognize(np.array(picture(p, height=96, pad=16, width=5).convert("L")), detail=0)) for p in pts]
    score = lambda got, want: sum(distance(plain(g), plain(w)) for g, w in zip(got, want)) / sum(len(plain(w)) for w in want)
    device, rows = P.resolve_device("auto"), []
    for k, path in enumerate(args.checkpoints.split(",")):
        model, data, cfg, ckpt = P.load_for_sampling(path, device)
        model.eval()
        if k == 0:
            test = P.create_datasets(P.restore({**ckpt["data_config"], "dataset": "data/korean.hand.parquet"}), merges=ckpt["merges"],
                                     sources=ckpt["sources"])[1]
            if args.unseen:
                seen = {c for t in test.bank_texts for c in t}
                pool = [chr(o) for o in range(0xAC00, 0xD7A4) if chr(o) not in seen]
                rng = np.random.default_rng(0)
                texts = ["".join(rng.choice(pool, rng.integers(2, 4))) for _ in range(args.n)]
                print(f"{len(pool)} syllables never written in the data", flush=True)
            elif args.single:
                from collections import Counter
                count = Counter(c for t in test.bank_texts for c in t if "가" <= c <= "힣")
                texts = [c for c, _ in count.most_common(args.n)]
                print(f"the {len(texts)} syllables the data has most, each written alone", flush=True)
            else:
                pick = np.random.default_rng(0).permutation(test.indices)[:args.n]
                texts = [test.bank_texts[i] for i in pick]
                keep = [j for j, t in enumerate(texts) if plain(t)]
                pick, texts = pick[keep], [texts[j] for j in keep]
                real = read([test.bank_points[i] for i in pick])
                rows.append(("the writer's own ink", "", score(real, texts)))
                print(rows[-1], flush=True)
        st, sid = data.stroke_tok, P.source_id(data, args.writer)
        blank = torch.from_numpy(data.encode_text(""))[None]
        guidances = [float(v) for v in args.guidance.split(",")] if cfg.label_drop > 0 else [1.0]
        for t, g in [(float(v), g) for v in args.temperatures.split(",") for g in guidances]:
            torch.manual_seed(0)
            words = []
            for a in range(0, len(texts), 64):
                chunk = texts[a:a + 64]
                C = torch.stack([torch.from_numpy(data.encode_text(x)) for x in chunk]).to(device)
                out = model.generate(torch.full((len(chunk), 1), st.BOS, device=device), C, cfg.max_seq_length - 1, temperature=t or 1.0, top_k=args.top_k or None,
                                     do_sample=t > 0, end_token=st.END, pad_token=st.PAD,
                                     source=torch.full((len(chunk),), sid, device=device), guidance=g, blank=blank).cpu().numpy()
                words += [(st.decode_words(o[1:]) or [np.zeros((0, 3))])[0] for o in out]
            got = read([w if len(w) else np.array([[0, 0, 1.0], [0, 0, 0]]) for w in words])
            rows.append((os.path.basename(os.path.dirname(path)), f"{t:g}" + (f", top-k {args.top_k}" if args.top_k else "") + (f", guidance {g:g}" if g != 1 else ""),
                         score(got, texts)))
            print(rows[-1], flush=True)
    text = "| model | temperature | jamo error rate |\n|---|---|---|\n" + "".join(f"| {a} | {b} | {c:.1%} |\n" for a, b, c in rows)
    open(args.out, "w", encoding="utf-8").write(text + f"\n{len(texts)} held-out words, read by EasyOCR (ko).\n")
    print(text)


def font():
    import matplotlib
    from matplotlib import font_manager
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.family"] = name
            break
    matplotlib.rcParams["axes.unicode_minus"] = False


def look(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    font()
    rng = np.random.default_rng(args.seed)
    every = list(lines(args.src))
    picks = rng.choice(len(every), args.n * 3, replace=False)
    shown = []
    for i in picks:
        rid, text, strokes = every[i]
        got, height = cut(text, strokes)
        if got is not None and len(got) > 1:
            shown.append((rid, text, got, height))
        if len(shown) == args.n:
            break
    colors = plt.cm.tab10.colors
    fig, axes = plt.subplots(len(shown), 2, figsize=(16, 1.5 * len(shown)), gridspec_kw={"width_ratios": [1, 1]}, squeeze=False)
    for (rid, text, got, height), (left, right) in zip(shown, axes):
        for k, (word, parts) in enumerate(got):
            for s in parts:
                left.plot(s[:, 0], -s[:, 1], color=colors[k % 10], lw=0.8)
        left.set_title(f"#{rid}  {text}", fontsize=9, loc="left")
        x = 0.0
        for k, (word, parts) in enumerate(got):
            for s in frame(parts, height):
                right.plot(s[:, 0] + x, -s[:, 1], color=colors[k % 10], lw=0.8)
            right.text(x, -0.09, word, fontsize=8, color=colors[k % 10])
            x += np.ptp(np.concatenate(frame(parts, height))[:, 0]) + 0.16
        right.axhline(0, color="#bbb", lw=0.5)
        right.axhline(HEIGHT, color="#ddd", lw=0.5)
        for ax in (left, right):
            ax.set_aspect("equal")
            ax.axis("off")
    right.set_title("words in the PenGPT frame (baseline y = 0, grey line at the target height)", fontsize=9)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(args.out)


def stats(args):
    """Widest gaps of each line, relative to its height: the spaces (one fewer than its words) and the widest gap left over."""
    space, inside = [], []
    for rid, text, strokes in lines(args.src):
        n = len(text.split())
        if n < 2 or not strokes:
            continue
        pts = np.concatenate(strokes)
        height = np.quantile(pts[:, 1], 0.98) - np.quantile(pts[:, 1], 0.02)
        box = np.array([[s[:, 0].min(), s[:, 0].max()] for s in strokes])
        order, gaps = np.argsort(box[:, 0]), []
        right = box[order[0], 1]
        for i in order[1:]:
            if box[i, 0] > right:
                gaps.append((box[i, 0] - right) / height)
            right = max(right, box[i, 1])
        gaps = sorted(gaps, reverse=True) + [0.0] * n
        space.append(gaps[n - 2])
        inside.append(gaps[n - 1])
    space, inside = np.array(space), np.array(inside)
    q = lambda a: " ".join(f"{v:.2f}" for v in np.quantile(a, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))
    print(f"{len(space)} lines of 2+ words; quantiles 1 5 10 25 50 75 90 95 99%")
    print(f"narrowest space / height: {q(space)}")
    print(f"widest other gap / height: {q(inside)}")
    print(f"ratio: {q(space / np.maximum(inside, 1e-3))}")


def sample(args):
    """Sentences written by one or more checkpoints, each at a few temperatures, one figure. With --layout the words are set as the
    writer sets them (tilt, wandering baseline, gaps of their own); without it on a ruler-straight baseline with even gaps."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pengpt as P
    from strokes import plot, to_strokes
    font()
    stats = json.load(open(args.layout)) if args.layout else None
    texts, temps, paths = args.text.split("|"), [float(t) for t in args.temperatures.split(",")], args.checkpoint.split(",")
    rows = [(text, i, t) for text in texts for i in range(len(paths)) for t in temps]
    fig, axes = plt.subplots(len(rows), 1, figsize=(10, 0.9 * len(rows)), squeeze=False)
    neats = [float(v) for v in args.neat.split(",")] if args.neat else [0.0]
    neats = neats * len(paths) if len(neats) == 1 else neats
    assert len(neats) == len(paths), "--neat takes one share, or one for each checkpoint"
    towards = args.toward.split(",") if args.toward else [""]
    towards = towards * len(paths) if len(towards) == 1 else towards
    assert len(towards) == len(paths), "--toward takes one, or one for each checkpoint"
    for i, (path, neat, toward) in enumerate(zip(paths, neats, towards)):
        model, data, cfg, ckpt = P.load_for_sampling(path, P.resolve_device("auto"))
        model.eval()
        name = os.path.basename(os.path.dirname(path)) + (f", toward {toward}" if toward else "") + (f", {neat:.0%} print" if neat else "")
        if neat or toward:  # as tools/pack.py --neat and --toward pack it
            from inference.pen import blend
            E = model.source_emb.weight.data
            E[P.source_id(data, args.writer)] = blend(E, list(data.sources), args.writer, neat, toward)
        for k, (text, where, t) in enumerate(rows):
            if where != i:
                continue
            params = P.SampleParams(temperature=t or 1.0, top_k=args.top_k or None, do_sample=t > 0, source=args.writer, seed=args.seed, space_width=args.space,
                                    guidance=args.guidance if cfg.label_drop > 0 else None,
                                    max_tokens=cfg.max_seq_length - 1, line_width=99)
            words = P.write_paragraph(model, data, text, params)
            placed = (human_layout(words, stats, np.random.default_rng(args.seed + k), line_width=99) if stats
                      else P.layout_words(words, params))
            ax = axes[k, 0]
            plot(ax, to_strokes(np.vstack(placed)) if placed else [], "#1a237e", 1.2)
            ax.set_title(f"{text}   ({name}, temperature {t:g})", fontsize=8, loc="left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(args.out)


def units(text):
    """What a stroke count is asked against: one for each Hangul syllable, one for any other letter or mark."""
    return [("가" <= c <= "힣") for c in text if not c.isspace()]


def ask_strokes(per_syllable, text):
    if not per_syllable:
        return None
    return round(sum(per_syllable if h else 1 for h in units(text)))


def strokes_test(args):
    """For a model trained with --hint: ask for so many strokes a syllable, then count the strokes it writes on held-out words and how
    often EasyOCR still reads them; and draw sentences at each ask with every stroke in a colour of its own."""
    import json
    import torch
    import easyocr
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pengpt as P
    from strokes import to_strokes
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from legible import distance, picture
    import unicodedata
    font()
    plain = lambda t: unicodedata.normalize("NFD", "".join(c for c in t if c.isalnum()))
    reader = easyocr.Reader(["ko", "en"], gpu=torch.cuda.is_available(), detector=False, verbose=False)
    read = lambda pts: ["".join(reader.recognize(np.array(picture(p, height=96, pad=16, width=5).convert("L")), detail=0)) for p in pts]
    score = lambda got, want: sum(distance(plain(g), plain(w)) for g, w in zip(got, want)) / sum(len(plain(w)) for w in want)
    per = lambda words, texts: sum(P.measure(w)[1] for w in words if len(w)) / sum(len(units(t)) for t in texts)
    device = P.resolve_device("auto")
    model, data, cfg, ckpt = P.load_for_sampling(args.checkpoint, device)
    model.eval()
    test = P.create_datasets(P.restore({**ckpt["data_config"], "dataset": "data/korean.hand.parquet"}), merges=ckpt["merges"],
                             sources=ckpt["sources"])[1]
    pick = np.random.default_rng(0).permutation(test.indices)[:args.n]
    texts = [test.bank_texts[i] for i in pick]
    keep = [j for j, t in enumerate(texts) if plain(t)]
    pick, texts = pick[keep], [texts[j] for j in keep]
    real = [test.bank_points[i] for i in pick]
    rows = [("the writer's own ink", per(real, texts), score(read(real), texts))]
    print(rows[-1], flush=True)
    st, sid, t = data.stroke_tok, P.source_id(data, args.writer), args.temperature
    asks = [float(v) for v in args.per_syllable.split(",")]
    for ps in asks:
        torch.manual_seed(0)
        words = []
        for a in range(0, len(texts), 64):
            chunk = texts[a:a + 64]
            C = torch.stack([torch.from_numpy(data.encode_text(x, None, ask_strokes(ps, x))) for x in chunk]).to(device)
            out = model.generate(torch.full((len(chunk), 1), st.BOS, device=device), C, cfg.max_seq_length - 1, temperature=t or 1.0,
                                 top_k=args.top_k or None, do_sample=t > 0, end_token=st.END, pad_token=st.PAD,
                                 source=torch.full((len(chunk),), sid, device=device)).cpu().numpy()
            words += [(st.decode_words(o[1:]) or [np.zeros((0, 3))])[0] for o in out]
        got = read([w if len(w) else np.array([[0, 0, 1.0], [0, 0, 0]]) for w in words])
        rows.append((f"asked {ps:g} a syllable" if ps else "not asked", per(words, texts), score(got, texts)))
        print(rows[-1], flush=True)
    text = "| | strokes a syllable | jamo error rate |\n|---|---|---|\n" + "".join(f"| {a} | {b:.2f} | {c:.1%} |\n" for a, b, c in rows)
    text += f"\n{len(texts)} held-out words, {os.path.basename(os.path.dirname(args.checkpoint))}, temperature {t:g}, top-k {args.top_k}.\n"
    open(args.out + ".md", "w", encoding="utf-8").write(text)
    print(text)

    stats = json.load(open(args.layout)) if args.layout else None
    sentences = args.text.split("|")
    colors = plt.cm.tab10.colors
    fig, axes = plt.subplots(len(asks), len(sentences), figsize=(6.5 * len(sentences), 1.1 * len(asks)), squeeze=False)
    orig = data.encode_text
    for r, ps in enumerate(asks):
        data.encode_text = lambda told, ink=None, strokes=None, ps=ps: orig(told, ink, strokes if strokes is not None else ask_strokes(ps, told))
        for c, sentence in enumerate(sentences):
            params = P.SampleParams(temperature=t or 1.0, top_k=args.top_k or None, do_sample=t > 0, source=args.writer, seed=args.seed,
                                    space_width=0.075, max_tokens=cfg.max_seq_length - 1, line_width=99)
            words = P.write_paragraph(model, data, sentence, params)
            placed = human_layout(words, stats, np.random.default_rng(args.seed), line_width=99) if stats else P.layout_words(words, params)
            ax = axes[r, c]
            for k, s in enumerate(to_strokes(np.vstack(placed)) if placed else []):
                ax.plot(s[:, 0], -s[:, 1], color=colors[k % 10], lw=1.3, solid_capstyle="round")
            n = sum(P.measure(w)[1] for w in words if len(w)) / len(units(sentence))
            ax.set_title(f"{'not asked' if not ps else f'asked {ps:g}'}: {n:.1f} strokes a syllable", fontsize=8, loc="left")
            ax.set_aspect("equal")
            ax.axis("off")
    data.encode_text = orig
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=130)
    print(args.out + ".png")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("sample")
    q.add_argument("--checkpoint", default="out/ko/best.pt")
    q.add_argument("--text", default="안녕하세요|민족사관고등학교 기말고사")
    q.add_argument("--temperatures", default="0,0.5,0.8")
    q.add_argument("--writer", default=WRITER)
    q.add_argument("--space", type=float, default=0.075)
    q.add_argument("--layout", default="", help="data/korean_layout.json to set words as the writer does")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--top_k", type=int, default=0)
    q.add_argument("--guidance", type=float, default=None, help="for a model trained with --label_drop; 2 when not given")
    q.add_argument("--neat", default="", help="share of the print hands' mean style mixed into --writer, as tools/pack.py --neat; one, or one for each checkpoint")
    q.add_argument("--toward", default="", help="name:reach, as tools/pack.py --toward; one, or one for each checkpoint (empty for none)")
    q.add_argument("--out", default="out/ko_samples.png")
    s_ = sub.add_parser("layout")
    s_.add_argument("--src", default="data/raw_ko/recordings.parquet")
    s_.add_argument("--out", default="data/korean_layout.json")
    g = sub.add_parser("legible")
    g.add_argument("--checkpoints", default="out/ko2/best.pt")
    g.add_argument("--temperatures", default="0,0.5")
    g.add_argument("--writer", default=WRITER)
    g.add_argument("--n", type=int, default=400)
    g.add_argument("--top_k", type=int, default=0)
    g.add_argument("--guidance", default="1", help="for a model trained with --label_drop: guidances to try, separated by commas")
    g.add_argument("--unseen", action="store_true", help="words made of syllables the data never has, in place of held-out words")
    g.add_argument("--single", action="store_true", help="the --n syllables the data has most, each alone: how well letters are shaped, "
                   "with no word around them for the reader to guess from")
    g.add_argument("--out", default="out/korean_legible.md")
    k_ = sub.add_parser("strokes")
    k_.add_argument("--checkpoint", default="out/ko5/last.pt")
    k_.add_argument("--per_syllable", default="0,3,4,5,6", help="strokes to ask for a syllable; 0 asks nothing")
    k_.add_argument("--temperature", type=float, default=0.3)
    k_.add_argument("--top_k", type=int, default=3)
    k_.add_argument("--writer", default=WRITER)
    k_.add_argument("--n", type=int, default=300)
    k_.add_argument("--text", default="안녕하세요|민족사관고등학교 기말고사")
    k_.add_argument("--layout", default="data/korean_layout.json")
    k_.add_argument("--seed", type=int, default=0)
    k_.add_argument("--out", default="out/ko_strokes")
    r = sub.add_parser("rmpp")
    r.add_argument("--src", default="data/raw_rmpp")
    r.add_argument("--out", default="data/rmpp.hand.parquet")
    for name in ("convert", "look", "stats"):
        s = sub.add_parser(name)
        s.add_argument("--src", default="data/raw_ko/recordings.parquet")
        s.add_argument("--out", default={"convert": "data/korean.hand.parquet", "look": "out/korean_cuts.png"}.get(name, ""))
        s.add_argument("--n", type=int, default=10)
        s.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    {"convert": convert, "look": look, "stats": stats, "sample": sample, "rmpp": rmpp, "layout": layout_stats, "legible": legible, "strokes": strokes_test}[args.cmd](args)


if __name__ == "__main__":
    main()
