"""One shareable picture: the new cat detector against the previous one.
Every number is read from the frozen-test score reports.

    python plot_improvement.py SCORES_DIR OUT.png

SCORES_DIR holds catdet_v1__*.json and c2_final__*.json for both test sets."""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

D, OUT = sys.argv[1], sys.argv[2]
MODE = "full1280"
def rep(name, tests):
    return json.load(open("%s/%s__%s.json" % (D, name, tests)))["modes"][MODE]
def at5(name):
    return rep(name, "catdet_tests_v2")["operating_point"]["cats_found_tolerant"]
def at_conf(name, key, tests="catdet_tests_v2", sset="all"):
    return rep(name, tests)["summary"][sset]["conf0.50"][key]

OLD, NEW = "catdet_v1", "c2_final"
rows = [  # (label, sub label, old, new)
    ("Cats found", "when both are set equally strict", at5(OLD), at5(NEW)),
    ("Dogs", None, at_conf(OLD, "dog_drawn_as_cat"), at_conf(NEW, "dog_drawn_as_cat")),
    ("Cows, goats, sheep", None,
     at_conf(OLD, "other_animal_drawn_as_cat", "catdet_tests_oa_v1", "other_animals"),
     at_conf(NEW, "other_animal_drawn_as_cat", "catdet_tests_oa_v1", "other_animals")),
    ("Other objects", None, at_conf(OLD, "not_animal_drawn_as_cat"), at_conf(NEW, "not_animal_drawn_as_cat")),
]
cats50 = (at_conf(OLD, "cats_found_tolerant"), at_conf(NEW, "cats_found_tolerant"))
for r in rows:
    print("%-20s old %5.1f%% (%d of %d)   new %5.1f%% (%d of %d)" % (
        r[0], 100 * r[2]["value"], r[2]["n"], r[2]["of"], 100 * r[3]["value"], r[3]["n"], r[3]["of"]))
print("cats at 0.5: old %.1f new %.1f" % (100 * cats50[0]["value"], 100 * cats50[1]["value"]))

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
C_OLD, C_NEW = "#8d959e", "#257de0"
fams = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ("Inter", "Figtree", "Noto Sans", "DejaVu Sans") if f in fams), "DejaVu Sans")
plt.rcParams.update({"font.family": font, "text.color": INK, "axes.edgecolor": GRID})

fig = plt.figure(figsize=(8, 5.7), dpi=200, facecolor=SURF)
ax = fig.add_axes([0.285, 0.215, 0.665, 0.545])
ax.set_facecolor(SURF)
H, GAP = 0.30, 0.04                      # bar thickness, surface gap between a pair
ys = [3.55, 2.0, 1.0, 0.0]               # the cats row sits apart from the three mistakes
def pct(v):
    v *= 100
    return ("%.0f%%" % v) if v >= 2 else ("%.1f%%" % v)
for y, (label, sub, o, n) in zip(ys, rows):
    for val, col, dy, bold in ((o["value"], C_OLD, +(H + GAP) / 2, False), (n["value"], C_NEW, -(H + GAP) / 2, True)):
        ax.barh(y + dy, 100 * val, height=H, color=col, linewidth=0, zorder=3)
        ax.text(100 * val + 1.4, y + dy, pct(val), va="center", ha="left", fontsize=11.5,
                fontweight="bold" if bold else "normal", color=INK if bold else INK2, zorder=4)
    ax.text(-2.5, y + (0.09 if sub else 0), label, va="center", ha="right", fontsize=11.5, color=INK, fontweight="bold" if sub else "normal")
    if sub:
        ax.text(-2.5, y - 0.22, sub, va="center", ha="right", fontsize=8.5, color=INK2)
ax.set_xlim(0, 100); ax.set_ylim(-0.55, 4.45)
ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9, color=INK2)
ax.set_yticks([]); ax.tick_params(axis="x", length=0, pad=6)
ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
for s in ("top", "right", "left", "bottom"):
    ax.spines[s].set_visible(False)
ax.axvline(0, color="#cfcfcf", linewidth=1, zorder=2)
# the two block headings
ax.text(0, 4.22, "FOUND  ·  higher is better", fontsize=8.5, color=INK2, va="center", ha="left")
ax.text(0, 2.62, "MISTAKEN FOR A CAT  ·  lower is better", fontsize=8.5, color=INK2, va="center", ha="left")
ax.plot([0, 100], [2.92, 2.92], color=GRID, linewidth=0.8, zorder=1)

fig.text(0.045, 0.935, "The new cat detector finds nearly twice the cats", fontsize=17, fontweight="bold", ha="left", va="center")
fig.text(0.045, 0.882, "and rarely mistakes other animals for one. Street images from contributors neither model saw in training.",
         fontsize=9.5, color=INK2, ha="left", va="center")
# legend
lx, ly = 0.045, 0.822
for i, (name, col) in enumerate((("Previous detector (version 1)", C_OLD), ("New detector (version 2)", C_NEW))):
    x = lx + i * 0.30
    fig.patches.append(plt.Rectangle((x, ly - 0.011), 0.018, 0.022, transform=fig.transFigure, color=col, linewidth=0))
    fig.text(x + 0.026, ly, name, fontsize=10, color=INK, ha="left", va="center")
foot = ("Cats found: each detector set so that 5%% of dogs are mistaken for cats (uncertainty about ±7 points). Mistakes: both at the same "
        "confidence, 0.5;\nat that setting the previous detector finds %s of cats and the new one %s, but the previous one also marks a third of dogs as cats.\n"
        "Test: %d cats, %d dogs, %d livestock animals and %d other objects, all labelled by people, in %s whole street images."
        % (pct(cats50[0]["value"]), pct(cats50[1]["value"]), rows[0][2]["of"], rows[1][2]["of"], rows[2][2]["of"], rows[3][2]["of"], "2,212"))
fig.text(0.045, 0.075, foot, fontsize=7.6, color=INK2, ha="left", va="center", linespacing=1.55)
fig.savefig(OUT, facecolor=SURF)
print("font", font, "| wrote", OUT)
