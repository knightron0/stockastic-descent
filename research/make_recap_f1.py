"""Minimal race cut of the four stock-LR runs: timing tower, val loss + LR, quiet lead-change line, final order.

  python3 research/make_recap_f1.py            # reads web/.env.local -> research/video/recap_f1.mp4 (+ .gif)
  python3 research/make_recap_f1.py --stills   # a few preview PNGs instead
"""
import json, subprocess, sys, urllib.request
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

here = Path(__file__).parent
out = here / "video"; out.mkdir(exist_ok=True)

# ------------------------------------------------------------------ data
env = dict(l.strip().split("=", 1) for l in open(here.parent / "web/.env.local") if "=" in l and not l.startswith("#"))
url, key = env["VITE_SUPABASE_URL"].rstrip("/"), env["VITE_SUPABASE_ANON_KEY"]

def get(path):
    rows, a = [], 0
    while True:
        req = urllib.request.Request(f"{url}/rest/v1/{path}", headers={"apikey": key, "Authorization": f"Bearer {key}",
                                                                      "Range": f"{a}-{a + 999}"})
        page = json.load(urllib.request.urlopen(req, timeout=30)); rows += page
        if len(page) < 1000:
            return rows
        a += 1000

NAMES = ("SP500", "SPCX", "NVDA", "ANT")
lr_rows, ev_rows = defaultdict(list), defaultdict(list)
for r in get("steps?select=run,step,lr&order=step"):
    lr_rows[r["run"]].append((r["step"], r["lr"]))
for r in get("evals?select=run,step,val_loss&order=step"):
    ev_rows[r["run"]].append((r["step"], r["val_loss"]))
LR = {n: np.array(lr_rows[n], dtype=float) for n in NAMES}
EV = {n: np.array(ev_rows[n], dtype=float) for n in NAMES}
TOTAL = int(max(LR[n][-1, 0] for n in NAMES))
E_STEPS = EV[NAMES[0]][:, 0]
for n in NAMES:
    assert np.array_equal(EV[n][:, 0], E_STEPS), n

# 9-eval (540-step) centered mean, window shrinking at the edges so the last point is the true final val loss
def smooth(v, h=4):
    return np.array([v[j - min(h, j, len(v) - 1 - j): j + min(h, j, len(v) - 1 - j) + 1].mean()
                     for j in range(len(v))])
SM = {n: smooth(EV[n][:, 1]) for n in NAMES}

def at(series, s):
    return float(np.interp(s, E_STEPS, series))

# ------------------------------------------------------------------ style: night-race broadcast graphics
BG, INK, INK2, INK3, GRID = "#ffffff", "#282828", "#504945", "#969696", "#e8e8e8"
COL = {"SP500": "#0E9972", "SPCX": "#EF402C", "NVDA": "#F7A224", "ANT": "#0155BF"}   # every mark is also name-labelled
for f in (here / "fonts").glob("Barlow-*.ttf"):
    font_manager.fontManager.addfont(str(f))
for f in (here / "fonts").glob("Geist*.ttf"):
    font_manager.fontManager.addfont(str(f))
SANS, MONO, SITE = ["Barlow", "DejaVu Sans"], ["Geist Mono", "DejaVu Sans Mono"], ["Geist", "DejaVu Sans"]
plt.rcParams.update({"font.family": SANS, "text.color": INK})

FPS, W, H = 30, 16, 9
fig = plt.figure(figsize=(W, H), dpi=120, facecolor=BG)

def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)

def box(x, y, w, h, fc, z=1, alpha=1.0):
    fig.patches.append(Rectangle((x, y), w, h, transform=fig.transFigure, fc=fc, ec="none", zorder=z, alpha=alpha))

# ------------------------------------------------------------------ timing
T_RACE, T_FLAG, T_END = 15.0, 1.5, 3.0
N_RACE, N_FLAG, N_END = (int(t * FPS) for t in (T_RACE, T_FLAG, T_END))
N_LIVE = N_RACE + N_FLAG

def step_at(f):  # steady pace: the opening used to fly by fastest, which is exactly where the order is noisiest
    t = min(f / (N_RACE - 1), 1.0)
    return E_STEPS[0] + (TOTAL - E_STEPS[0]) * t

# per-frame ranks, eased row slots, lead changes, position-change arrows (all precomputed: frame-deterministic)
# Hysteresis: two runs only swap places once the chaser is ahead by more than HYST val loss, so near-ties
# don't reshuffle the tower every frame. The final frame always shows the true order.
HYST = 0.002
RANK_F = np.zeros((N_LIVE, len(NAMES)), dtype=int)
SLOT = np.zeros((N_LIVE, len(NAMES))); pos = None
GRID_UNTIL = 1000                                                 # starting grid holds until the order means something
order = list(np.argsort([at(SM[n], GRID_UNTIL) for n in NAMES]))  # run indices, P1 first
for f in range(N_LIVE):
    vals = np.array([at(SM[n], step_at(f)) for n in NAMES])
    th = 0.0 if f >= N_RACE - 1 else (np.inf if step_at(f) < GRID_UNTIL else HYST)
    for _ in range(len(order)):
        for i in range(len(order) - 1):
            if vals[order[i + 1]] < vals[order[i]] - th:
                order[i], order[i + 1] = order[i + 1], order[i]
    RANK_F[f] = np.argsort(order)
    pos = RANK_F[f].astype(float) if pos is None else pos + (RANK_F[f] - pos) * 0.2
    SLOT[f] = pos
LEADER_F = [NAMES[int(np.argmin(r))] for r in RANK_F]
LEAD_EVENTS = [(f, LEADER_F[f]) for f in range(1, N_LIVE) if LEADER_F[f] != LEADER_F[f - 1] and step_at(f) > 1500]

YLIM = np.zeros((N_LIVE, 2)); yl = None
for f in range(N_LIVE):
    cur = [at(SM[n], step_at(f)) for n in NAMES]
    tgt = np.array([min(cur) - 0.03, max(cur) + 0.16])
    yl = tgt if yl is None else yl + (tgt - yl) * 0.06
    yl[0] = min(yl[0], tgt[0])
    YLIM[f] = yl
LR_LO = min(LR[n][LR[n][:, 0] > 200, 1].min() for n in NAMES) * 1e3 - 0.15
LR_HI = max(LR[n][:, 1].max() for n in NAMES) * 1e3 + 0.15

# ------------------------------------------------------------------ pieces (minimal: type, hairlines, colour only for identity)
TX, TW = 0.06, 0.24                     # timing tower
ROW_H, ROW_TOP = 0.09, 0.58
CX = 0.38                               # charts column

def hair(x, y, w, c=GRID):
    fig.lines.append(Line2D([x, x + w], [y, y], transform=fig.transFigure, color=c, lw=1.2, zorder=1))

def header():
    """The site's own header: title + tagline, as on stockasticdescent.live."""
    fig.text(TX, 0.915, "stockasticdescent.live", fontsize=30, weight="bold", family=SITE, va="center")
    fig.text(TX, 0.86, "Four identical LLMs. The only difference: each one's learning rate is set live by a stock price.",
             fontsize=15, color=INK3, family=SITE, va="center")
    hair(TX, 0.82, 0.92 - TX)

def tower(f):
    s = step_at(f)
    fig.text(TX, 0.75, "STEP", fontsize=14, color=INK3, weight="semibold", va="center")
    fig.text(TX + TW, 0.75, f"{int(s):,}", fontsize=30, weight="semibold", va="center", ha="right", family=MONO)
    hair(TX, 0.69, TW * min(s / TOTAL, 1), INK3)                 # progress hairline
    hair(TX + TW * min(s / TOTAL, 1), 0.69, TW * (1 - min(s / TOTAL, 1)))
    rows, ranks = SLOT[f], RANK_F[f]
    lead = NAMES[int(np.argmin(ranks))]
    best = at(SM[lead], s)
    for i in range(len(NAMES)):
        y = ROW_TOP - i * ROW_H
        fig.text(TX, y, f"{i + 1}", fontsize=20, color=INK if i == 0 else INK3, weight="semibold", va="center",
                 family=MONO)
    for j, n in enumerate(NAMES):
        y = ROW_TOP - rows[j] * ROW_H
        box(TX + 0.035, y - 0.018, 0.004, 0.036, COL[n], z=3)
        fig.text(TX + 0.05, y, n, fontsize=24, weight="semibold", va="center", color=INK if n == lead else INK2)
        gap = "" if (n == lead or s < GRID_UNTIL) else f"{at(SM[n], s) - best:+.3f}"
        fig.text(TX + TW, y, gap, fontsize=16, color=INK3, va="center", ha="right", family=MONO)

def banner(f):
    """One quiet line under the tower on each lead change, and at the finish."""
    if f >= N_RACE:
        n, txt, age = LEADER_F[-1], f"{LEADER_F[-1]} wins", f - N_RACE
    else:
        ev = [e for e in LEAD_EVENTS if e[0] <= f]
        if not ev or f - ev[-1][0] > int(1.8 * FPS):
            return
        (f0, n), age = ev[-1], f - ev[-1][0]
        txt = f"{n} takes the lead"
        age = min(age, int(1.8 * FPS) - age)                     # fade in and out
    a = ease(age / 8)
    y = ROW_TOP - 3.5 * ROW_H - 0.07
    box(TX, y - 0.012, 0.004, 0.024, COL[n], z=3, alpha=a)
    fig.text(TX + 0.015, y, txt, fontsize=18, weight="semibold", color=INK, va="center", alpha=a)

def axes(rect):
    ax = fig.add_axes(rect)
    ax.patch.set_alpha(0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, labelsize=11, colors=INK3, pad=6)
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
    ax.set_xlim(0, TOTAL); ax.set_xticks([])
    return ax

def head_labels(ax, x, heads, gap, size=13):
    heads.sort(reverse=True)
    for _ in range(40):
        for i in range(len(heads) - 1):
            d = heads[i][0] - heads[i + 1][0]
            if d < gap:
                heads[i][0] += (gap - d) / 2; heads[i + 1][0] -= (gap - d) / 2
    for yy, n in heads:
        ax.annotate(n, (x, yy), xytext=(10, 0), textcoords="offset points", va="center", fontsize=size,
                    weight="semibold", color=INK2, annotation_clip=False)

def charts(f):
    s = step_at(f)
    k = int(np.searchsorted(E_STEPS, s, side="right"))
    xs = np.append(E_STEPS[:k], s)
    lead = LEADER_F[f]

    fig.text(CX, 0.75, "val loss", fontsize=14, color=INK3, weight="semibold", va="center")
    ax = axes([CX, 0.33, 0.54, 0.38])
    lo, hi = YLIM[f]
    ax.set_ylim(lo, hi); ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    heads = []
    for n in sorted(NAMES, key=lambda n: n == lead):              # leader on top
        ys = np.append(SM[n][:k], at(SM[n], s))
        ax.plot(xs, ys, color=COL[n], lw=2.6 if n == lead else 1.8, alpha=1,
                solid_capstyle="round", zorder=4 if n == lead else 3)
        ax.plot(s, ys[-1], "o", color=COL[n], ms=8, mec=BG, mew=2, zorder=6)
        heads.append([ys[-1], n])
    head_labels(ax, s, heads, (hi - lo) * 0.07)

    fig.text(CX, 0.24, "learning rate", fontsize=14, color=INK3, weight="semibold", va="center")
    ax2 = axes([CX, 0.08, 0.54, 0.13])
    ax2.set_ylim(LR_LO, LR_HI); ax2.set_yticks([]); ax2.grid(False)
    for n in NAMES:
        d = LR[n]; j = int(np.searchsorted(d[:, 0], s, side="right"))
        if j > 1:
            sub = np.vstack([d[:j:5], d[j - 1]])
            ax2.plot(sub[:, 0], sub[:, 1] * 1e3, color=COL[n], lw=1.4, zorder=3)
            ax2.plot(d[j - 1, 0], d[j - 1, 1] * 1e3, "o", color=COL[n], ms=5, mec=BG, mew=1.4, zorder=5)

# ------------------------------------------------------------------ final card
FINAL = sorted(NAMES, key=lambda n: SM[n][-1])

def classification(f):
    x, w = 0.34, 0.32
    best = SM[FINAL[0]][-1]
    a = ease(f / 10)
    fig.text(x, 0.74, f"final · {TOTAL:,} steps", fontsize=16, color=INK3, weight="semibold", va="center", alpha=a)
    for i, n in enumerate(FINAL):
        b = ease((f - 6 - 4 * i) / 10)
        y = 0.63 - i * 0.11
        if i:
            hair(x, y + 0.055, w)
        fig.text(x, y, f"{i + 1}", fontsize=26, family=MONO, color=INK if i == 0 else INK3, va="center", alpha=b)
        box(x + 0.04, y - 0.022, 0.004, 0.044, COL[n], z=3, alpha=b)
        fig.text(x + 0.056, y, n, fontsize=32, weight="semibold", va="center", color=INK if i == 0 else INK2, alpha=b)
        fig.text(x + w, y, f"{SM[n][-1]:.3f}" if i == 0 else f"+{SM[n][-1] - best:.3f}", fontsize=20,
                 family=MONO, color=INK if i == 0 else INK3, va="center", ha="right", alpha=b)

# ------------------------------------------------------------------ frames
def frame(i):
    fig.clf(); fig.patches.clear(); fig.lines.clear()
    if i < N_LIVE:
        header(); tower(i); charts(i); banner(i)
    else:
        header(); classification(i - N_LIVE)

TOTAL_FRAMES = N_LIVE + N_END

if __name__ == "__main__":
    print("lead changes shown:", [(round(step_at(f)), n) for f, n in LEAD_EVENTS])
    if "--stills" in sys.argv:
        picks = [("mid", int(N_RACE * 0.6))] + [(f"lead{j}", f + 8) for j, (f, _) in enumerate(LEAD_EVENTS[-1:])]
        picks += [("flag", N_LIVE - 1), ("end", TOTAL_FRAMES - 1)]
        for name, i in picks:
            frame(i); fig.savefig(out / f"f1_{name}.png", facecolor=BG, dpi=60)
        sys.exit()
    mp4 = out / "recap_f1.mp4"
    writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
    with writer.saving(fig, str(mp4), dpi=120):
        for i in range(TOTAL_FRAMES):
            frame(i); writer.grab_frame(facecolor=BG)
    print("wrote", mp4, f"({TOTAL_FRAMES / FPS:.1f}s)")
    gif = out / "recap_f1.gif"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                    "fps=20,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer",
                    str(gif)], check=True)
    print("wrote", gif)
