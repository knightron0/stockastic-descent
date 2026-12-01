"""~10s Twitter recap of the four stock-LR runs, step 0 -> 9,375.

  race     val loss (zooming with the pack) over the live LR, with a leaderboard that re-sorts as ranks change
  end      who won, and who led the most

    python3 research/make_recap.py            # reads web/.env.local -> research/video/recap.mp4 (+ .gif)
    python3 research/make_recap.py --stills   # a few preview PNGs instead
"""
import json, subprocess, sys, urllib.request
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Ellipse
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
LR = {n: np.array(lr_rows[n], dtype=float) for n in NAMES}       # (step, lr)
EV = {n: np.array(ev_rows[n], dtype=float) for n in NAMES}       # (step, val)
TOTAL = int(max(LR[n][-1, 0] for n in NAMES))
E_STEPS = EV[NAMES[0]][:, 0]
for n in NAMES:
    assert np.array_equal(EV[n][:, 0], E_STEPS), n

# centered rolling mean whose window shrinks at the edges, so the last point is the true final val loss.
# 9 evals = 540 steps: enough to stop eval noise from reshuffling the board every frame.
def smooth(v, h=4):
    return np.array([v[j - min(h, j, len(v) - 1 - j): j + min(h, j, len(v) - 1 - j) + 1].mean()
                     for j in range(len(v))])
SM = {n: smooth(EV[n][:, 1]) for n in NAMES}
RANKS = np.stack([SM[n] for n in NAMES]).argsort(axis=0).argsort(axis=0) + 1

def at(series, s):
    return float(np.interp(s, E_STEPS, series))

def lr_at(n, s):
    return float(np.interp(s, LR[n][:, 0], LR[n][:, 1]))

# story numbers for the end card
lead_idx = RANKS.argmin(axis=0)                                  # index of the #1 run at each eval
winner = NAMES[lead_idx[-1]]
most = max(NAMES, key=lambda n: np.sum(lead_idx == NAMES.index(n)))
most_pct = round(100 * np.mean(lead_idx == NAMES.index(most)))
win_from = int(E_STEPS[max(j for j in range(len(E_STEPS)) if lead_idx[j] != lead_idx[-1]) + 1])
lead_changes = int(np.sum(lead_idx[1:] != lead_idx[:-1]))

# ------------------------------------------------------------------ style: editorial (after thinkingmachines.ai/blog)
# white page, warm near-black ink, serif headline, grotesk labels, mono numbers, hairlines instead of boxes
BG, INK, INK2, INK3, RULE, GRID = "#ffffff", "#282828", "#504945", "#969696", "#dcdcdc", "#efefef"
COL = {"SP500": "#0E9972", "SPCX": "#EF402C", "NVDA": "#F7A224", "ANT": "#0155BF"}   # their brand palette, CVD-checked
for f in (here / "fonts").glob("Geist*.ttf"):
    font_manager.fontManager.addfont(str(f))
for p_ in (Path("/Library/Fonts/Iowan Old Style.ttc"), Path("/System/Library/Fonts/Supplemental/Iowan Old Style.ttc")):
    if p_.exists():
        font_manager.fontManager.addfont(str(p_))
SERIF, SANS, MONO = ["Iowan Old Style", "Georgia", "DejaVu Serif"], ["Geist", "DejaVu Sans"], ["Geist Mono", "DejaVu Sans Mono"]
plt.rcParams.update({"font.family": SANS, "text.color": INK})

FPS, W, H = 30, 16, 9
fig = plt.figure(figsize=(W, H), dpi=120, facecolor=BG)

def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)

def hline(x0, x1, y, color=RULE, lw=1.0, z=1):
    fig.lines.append(plt.Line2D([x0, x1], [y, y], transform=fig.transFigure, color=color, lw=lw, zorder=z))

# ------------------------------------------------------------------ timing
T_RACE, T_HOLD, T_END = 10.0, 1.5, 2.5
N_RACE, N_HOLD, N_END = (int(t * FPS) for t in (T_RACE, T_HOLD, T_END))

def step_at(f):  # race frame -> step: quick start, slows slightly into the finish so the late pass reads
    t = min(f / (N_RACE - 1), 1.0)
    return E_STEPS[0] + (TOTAL - E_STEPS[0]) * (1 - (1 - t) ** 1.2)

# leaderboard rows ease toward their slot (precomputed so every frame is deterministic)
SLOT = np.zeros((N_RACE + N_HOLD, len(NAMES))); pos = None
for f in range(len(SLOT)):
    s = step_at(f)
    target = np.array([at(SM[n], s) for n in NAMES]).argsort().argsort().astype(float)
    pos = target if pos is None else pos + (target - pos) * 0.35
    SLOT[f] = pos

# val-loss y-zoom: follows the pack down so the four lines separate as they converge (eased, frame-deterministic)
YLIM = np.zeros((N_RACE + N_HOLD, 2)); yl = None
for f in range(len(YLIM)):
    cur = [at(SM[n], step_at(f)) for n in NAMES]
    tgt = np.array([min(cur) - 0.03, max(cur) + 0.16])
    yl = tgt if yl is None else yl + (tgt - yl) * 0.12
    yl[0] = min(yl[0], tgt[0])                                   # never let the pack fall off the bottom
    YLIM[f] = yl
LR_LO = min(LR[n][LR[n][:, 0] > 200, 1].min() for n in NAMES) * 1e3 - 0.15
LR_HI = max(LR[n][:, 1].max() for n in NAMES) * 1e3 + 0.15

# ------------------------------------------------------------------ the race
L, R = 0.06, 0.94                       # page margins
LOSS = (L + 0.035, 0.40, 0.52, 0.36)            # axes rects: x, y, w, h
LRP = (L + 0.035, 0.09, 0.52, 0.19)
BX = 0.70                               # leaderboard column

def caption(x, y, text):
    fig.text(x, y, text, fontsize=15, color=INK3, va="bottom")

def axes(rect):
    ax = fig.add_axes(rect)
    ax.patch.set_alpha(0)
    for k_, sp in ax.spines.items():
        sp.set_visible(k_ == "bottom"); sp.set_color(RULE)
    ax.tick_params(length=0, labelsize=12, colors=INK3, pad=8)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_family(MONO)
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
    ax.set_xlim(0, TOTAL)
    return ax

def head_labels(ax, x, heads, gap):
    heads.sort(reverse=True)
    for _ in range(40):
        for i in range(len(heads) - 1):
            d = heads[i][0] - heads[i + 1][0]
            if d < gap:
                heads[i][0] += (gap - d) / 2; heads[i + 1][0] -= (gap - d) / 2
    for yy, n in heads:
        ax.annotate(n, (x, yy), xytext=(12, 0), textcoords="offset points", va="center", fontsize=13,
                    color=INK2, annotation_clip=False)

MONO_FMT = lambda fmt: FuncFormatter(lambda v, _: fmt(v))

def race(f):
    s = step_at(f)
    fig.text(L, 0.885, "Each LLM\u2019s learning rate is a stock price.", fontsize=40, family=SERIF, va="center")
    fig.text(R, 0.885, f"{int(s):,} / {TOTAL:,}", fontsize=17, family=MONO, color=INK3, ha="right", va="center")
    hline(L, R, 0.83)
    hline(L, L + (R - L) * s / TOTAL, 0.83, color=INK, lw=1.6, z=2)

    k = int(np.searchsorted(E_STEPS, s, side="right"))
    xs = np.append(E_STEPS[:k], s)
    ranked = sorted(NAMES, key=lambda n: at(SM[n], s))
    kfmt = MONO_FMT(lambda v: f"{v / 1000:.0f}k")

    # --- val loss (smoothed), zooming with the pack
    caption(L, LOSS[1] + LOSS[3] + 0.025, "Validation loss  \u2193")
    ax = axes(LOSS)
    lo, hi = YLIM[min(f, len(YLIM) - 1)]
    ax.set_ylim(lo, hi); ax.set_xticks([3000, 6000, 9000]); ax.xaxis.set_major_formatter(kfmt)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4)); ax.yaxis.set_major_formatter(MONO_FMT(lambda v: f"{v:.2f}"))
    heads = []
    for n in reversed(ranked):                                  # leader drawn on top
        ys = np.append(SM[n][:k], at(SM[n], s))
        ax.plot(xs, ys, color=COL[n], lw=2.4, solid_capstyle="round", solid_joinstyle="round",
                zorder=4 if n == ranked[0] else 3)
        ax.plot(s, ys[-1], "o", color=COL[n], ms=8, mec=BG, mew=2, zorder=6)
        heads.append([ys[-1], n])
    head_labels(ax, s, heads, (hi - lo) * 0.07)

    # --- learning rate
    caption(L, LRP[1] + LRP[3] + 0.025, "Learning rate (\u00d710\u207b\u00b3)")
    ax2 = axes(LRP)
    ax2.set_ylim(LR_LO, LR_HI); ax2.set_xticks([3000, 6000, 9000]); ax2.xaxis.set_major_formatter(kfmt)
    ax2.yaxis.set_major_locator(plt.MultipleLocator(0.5)); ax2.yaxis.set_major_formatter(MONO_FMT(lambda v: f"{v:.1f}"))
    lheads = []
    for n in NAMES:
        d = LR[n]; j = int(np.searchsorted(d[:, 0], s, side="right"))
        if j > 1:
            sub = np.vstack([d[:j:5], d[j - 1]])
            ax2.plot(sub[:, 0], sub[:, 1] * 1e3, color=COL[n], lw=1.8, solid_capstyle="round", zorder=3)
            ax2.plot(d[j - 1, 0], d[j - 1, 1] * 1e3, "o", color=COL[n], ms=6.5, mec=BG, mew=1.8, zorder=5)
            lheads.append([d[j - 1, 1] * 1e3, n])
    head_labels(ax2, s, lheads, (LR_HI - LR_LO) * 0.17)

    # --- standings: hairline-ruled list, rows slide between slots
    top, row_h = 0.70, 0.15
    caption(BX, LOSS[1] + LOSS[3] + 0.025, "Standings")
    fig.text(R, LOSS[1] + LOSS[3] + 0.025, "val loss", fontsize=15, color=INK3, va="bottom", ha="right")
    for i in range(len(NAMES) + 1):
        hline(BX, R, top + row_h / 2 - i * row_h)
    for i in range(len(NAMES)):
        fig.text(BX, top - i * row_h, f"{i + 1:02d}", fontsize=17, family=MONO, color=INK3, va="center")
    rows = SLOT[min(f, len(SLOT) - 1)]
    for j, n in enumerate(NAMES):
        ry = top - rows[j] * row_h
        lead = n == ranked[0]
        fig.patches.append(Ellipse((BX + 0.05, ry), 0.015 * H / W, 0.015, transform=fig.transFigure, color=COL[n]))
        fig.text(BX + 0.065, ry, n, fontsize=30, va="center", color=INK if lead else INK2,
                 weight="medium" if lead else "normal")
        fig.text(R, ry, f"{at(SM[n], s):.3f}", fontsize=24, family=MONO, va="center", ha="right",
                 color=INK if lead else INK3)

# ------------------------------------------------------------------ end card
def end(f):
    race(N_RACE + N_HOLD - 1)
    a = ease(f / 9)
    fig.patches.append(plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, fc=BG, ec="none", alpha=0.96 * a,
                                     zorder=20))
    b = ease((f - 5) / 10)
    w_ = 0.05 * ease((f - 10) / 12)
    fig.lines.append(plt.Line2D([0.5 - w_, 0.5 + w_], [0.355, 0.355], transform=fig.transFigure, color=COL[winner],
                                lw=5, solid_capstyle="round", zorder=21, alpha=b))
    fig.text(0.5, 0.58, f"{winner} wins.", ha="center", va="center", fontsize=104, family=SERIF, color=INK,
             alpha=b, zorder=21)
    c = ease((f - 16) / 10)
    fig.text(0.5, 0.45, f"It took the lead at step {win_from:,} of {TOTAL:,}.", ha="center", va="center",
             fontsize=26, color=INK3, alpha=c, zorder=21)
    d = ease((f - 30) / 10)
    fig.text(0.5, 0.18, "stockasticdescent.live", ha="center", va="center", fontsize=20, family=MONO,
             color=INK2, alpha=d, zorder=21)

def frame(i):
    fig.clf(); fig.patches.clear(); fig.lines.clear()
    if i < N_RACE + N_HOLD:
        race(i)
    else:
        end(i - N_RACE - N_HOLD)

TOTAL_FRAMES = N_RACE + N_HOLD + N_END

if __name__ == "__main__":
    print(f"winner {winner} (lead from {win_from}), most-led {most} {most_pct}%, {lead_changes} lead changes")
    if "--stills" in sys.argv:
        for name, i in (("early", int(N_RACE * 0.25)), ("mid", int(N_RACE * 0.6)), ("final", N_RACE + N_HOLD - 1),
                        ("end", TOTAL_FRAMES - 1)):
            frame(i); fig.savefig(out / f"recap_{name}.png", facecolor=BG, dpi=60)
        sys.exit()
    mp4 = out / "recap.mp4"
    writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
    with writer.saving(fig, str(mp4), dpi=120):
        for i in range(TOTAL_FRAMES):
            frame(i); writer.grab_frame(facecolor=BG)
    print("wrote", mp4, f"({TOTAL_FRAMES / FPS:.1f}s)")
    gif = out / "recap.gif"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                    "fps=20,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer",
                    str(gif)], check=True)
    print("wrote", gif)
