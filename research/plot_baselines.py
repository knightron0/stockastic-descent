"""Live stock-LR runs vs the const / wsd / linear baselines: val loss and LR by step.

  uv run --with matplotlib python research/plot_baselines.py   # reads web/.env.local, writes research/baselines_vs_stocks.png
"""
import json, os, urllib.request
from collections import defaultdict
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

here = Path(__file__).parent
for f in (here / "fonts").glob("Geist-*.ttf"):
    font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Geist"

env = dict(l.strip().split("=", 1) for l in open(here.parent / "web/.env.local") if "=" in l and not l.startswith("#"))
url, key = env["VITE_SUPABASE_URL"].rstrip("/"), env["VITE_SUPABASE_ANON_KEY"]


def get(path):
    out, a = [], 0
    while True:
        req = urllib.request.Request(f"{url}/rest/v1/{path}", headers={"apikey": key, "Authorization": f"Bearer {key}",
                                                                      "Range": f"{a}-{a + 999}"})
        rows = json.load(urllib.request.urlopen(req, timeout=30))
        out += rows
        if len(rows) < 1000:
            return out
        a += 1000


runs = {}   # name -> (steps, lrs, eval_steps, val_losses)
lr_rows, ev_rows = defaultdict(list), defaultdict(list)
for r in get("steps?select=run,step,lr&order=step"):
    lr_rows[r["run"]].append((r["step"], r["lr"]))
for r in get("evals?select=run,step,val_loss&order=step"):
    ev_rows[r["run"]].append((r["step"], r["val_loss"]))
for n in ("SP500", "SPCX", "ANT", "NVDA"):
    s, l = zip(*lr_rows[n]); es, ev = zip(*ev_rows[n])
    runs[n] = (s, l, es, ev)
for n in ("const", "wsd", "linear"):
    d = json.load(open(here / "baselines" / f"{n}.json"))
    s, l, _ = zip(*d["steps"]); es, ev = zip(*d["evals"])
    runs[n] = (s, l, es, ev)

COLORS = {"SP500": "#2a78d6", "SPCX": "#eb6834", "ANT": "#1baf7a", "NVDA": "#eda100",
          "const": "#e87ba4", "wsd": "#008300", "linear": "#6250d6"}
STOCK = {"SP500", "SPCX", "ANT", "NVDA"}
ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
now = max(runs["SP500"][0])

fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8.6), sharex=True, gridspec_kw={"height_ratios": [1.7, 1]},
                             facecolor=surface)
for ax in (a1, a2):
    ax.set_facecolor(surface)
    ax.grid(axis="y", color=grid, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(muted)
    ax.tick_params(colors=muted, labelsize=9)
    ax.axvline(now, color=muted, lw=1, ls=":", zorder=1)

for n, (s, l, es, ev) in runs.items():
    style = dict(color=COLORS[n], lw=2, ls="-" if n in STOCK else (0, (5, 2)), solid_capstyle="round")
    label = f"{n} (stock)" if n in STOCK else f"{n} (baseline)"
    a1.plot(es, ev, label=label, **style)
    a2.plot(s, [x * 1e3 for x in l], **{**style, "lw": 1.6})

# end labels: stocks at "now", baselines at the end of the run (text in ink, a colored dot carries identity)
def end_labels(names, x_of, pad):
    pts = sorted(((runs[n][3][-1], n) for n in names), reverse=True)
    ys, last = [], None
    for v, n in pts:                         # nudge apart so labels never collide
        y = v if last is None else min(v, last - 0.05)
        ys.append((y, v, n)); last = y
    for y, v, n in ys:
        x = x_of(n)
        a1.plot([x], [v], "o", ms=7, color=COLORS[n], mec=surface, mew=2, zorder=5)
        a1.annotate(f"{n}  {v:.3f}", (x, y), xytext=(pad, 0), textcoords="offset points", va="center",
                    fontsize=9, color=ink)
end_labels(STOCK, lambda n: runs[n][2][-1], 8)
end_labels(("const", "wsd", "linear"), lambda n: runs[n][2][-1], 8)

a1.set_ylim(2.9, 4.6)
a1.set_ylabel("validation loss", color=muted)
a1.text(now, 4.6, f"  stock runs today (step {now:,})", color=muted, fontsize=9, va="top")
a1.set_title("Stock-driven LR runs vs plain-schedule baselines, d8 on the same data order",
             loc="left", fontsize=13, color=ink, fontweight="semibold", pad=12)
a1.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=ink, ncol=2, bbox_to_anchor=(1, 0.93))

a2.set_ylabel("learning rate (×1e-3)", color=muted)
a2.set_xlabel("step", color=muted)
a2.set_xlim(0, 9375 * 1.09)
a2.set_ylim(0, 3.9)
fig.tight_layout()
out = here / "baselines_vs_stocks.png"
fig.savefig(out, dpi=160, facecolor=surface)
print(out)
