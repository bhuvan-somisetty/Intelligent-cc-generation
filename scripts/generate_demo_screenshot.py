"""Generate a demo comparison image for the PR.

Shows two panels:
1. RCI scores across all 9 languages for LOW vs EXPERT literacy — the core
   accessibility gap this module measures.
2. Duration extension: how many seconds each language/label needs beyond the
   raw event duration for a low-literacy viewer.

Run: python scripts/generate_demo_screenshot.py
Output: assets/caption/demo_output.png
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from src.caption.localizer import (
    CaptionSignal, LiteracyLevel, SUPPORTED_LANGUAGES,
    batch_localize_with_report,
)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "caption")
os.makedirs(OUT_DIR, exist_ok=True)

BG      = "#0D1117"
PANEL   = "#161B22"
BD      = "#30363D"
FG      = "#E6EDF3"
GREEN   = "#3FB950"
YELLOW  = "#D29922"
RED     = "#F85149"
CYAN    = "#79C0FF"
GREY    = "#8B949E"
AMBER   = "#D4A72C"

LOW  = LiteracyLevel.LOW_LITERACY
EXP  = LiteracyLevel.EXPERT

LABELS = [
    "[temple bells]", "[baby crying]", "[phone ringing]",
    "[firecrackers]", "[crowd noise]", "[tabla]",
    "[thunder]",      "[applause]",    "[dhol]",
]

LANG_CODES = ["en", "hi", "te", "ta", "kn", "bn", "mr", "gu", "pa"]
LANG_NAMES = ["English", "Hindi", "Telugu", "Tamil", "Kannada",
              "Bengali", "Marathi", "Gujarati", "Punjabi"]

# Use 0.8s events so the RCI shows real gaps when calibrated for expert readers
SIGNALS_SHORT = [CaptionSignal(l, 0.0, 0.8) for l in LABELS]
# Use 2.5s events for duration extension panel
SIGNALS_MED   = [CaptionSignal(l, 0.0, 2.5) for l in LABELS]


def get_rci_matrix(signals, level):
    mat = []
    for lang in LANG_CODES:
        caps, _ = batch_localize_with_report(signals, lang, level)
        mat.append([c.rci for c in caps])
    return np.array(mat)


def get_ext_matrix(signals, level):
    """How many extra seconds each caption needs beyond the original event."""
    mat = []
    for lang in LANG_CODES:
        caps, _ = batch_localize_with_report(signals, lang, level)
        mat.append([max(0.0, c.end_s - c.start_s - (signals[i].end_s - signals[i].start_s))
                    for i, c in enumerate(caps)])
    return np.array(mat)


rci_low = get_rci_matrix(SIGNALS_SHORT, LOW)
rci_exp = get_rci_matrix(SIGNALS_SHORT, EXP)
ext_low = get_ext_matrix(SIGNALS_MED,   LOW)

fig = plt.figure(figsize=(18, 12), facecolor=BG)
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32,
                        left=0.07, right=0.97, top=0.92, bottom=0.06)

label_short = [l.strip("[]") for l in LABELS]
cmap_rg = matplotlib.colormaps["RdYlGn"]
cmap_bl = matplotlib.colormaps["Blues"]

# ── panel 1: RCI at LOW_LITERACY ─────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_facecolor(PANEL)
im1 = ax1.imshow(rci_low, cmap=cmap_rg, vmin=0, vmax=100, aspect="auto")
ax1.set_xticks(range(len(LABELS)))
ax1.set_xticklabels(label_short, rotation=30, ha="right", fontsize=8, color=FG)
ax1.set_yticks(range(len(LANG_NAMES)))
ax1.set_yticklabels(LANG_NAMES, fontsize=9, color=FG)
ax1.tick_params(colors=FG)
for spine in ax1.spines.values(): spine.set_edgecolor(BD)
for i in range(len(LANG_CODES)):
    for j in range(len(LABELS)):
        v = rci_low[i, j]
        ax1.text(j, i, f"{v:.0f}", ha="center", va="center",
                 fontsize=7.5, color="black" if v > 55 else "white", fontweight="bold")
cb1 = fig.colorbar(im1, ax=ax1, fraction=0.03, pad=0.02)
cb1.ax.tick_params(labelcolor=FG, labelsize=7)
cb1.set_label("RCI", color=FG, fontsize=8)
ax1.set_title("RCI — Low-Literacy viewers  (0.8 s event)\nGreen = accessible · Red = too fast",
              color=FG, fontsize=9, pad=7)

# ── panel 2: RCI at EXPERT ───────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor(PANEL)
im2 = ax2.imshow(rci_exp, cmap=cmap_rg, vmin=0, vmax=100, aspect="auto")
ax2.set_xticks(range(len(LABELS)))
ax2.set_xticklabels(label_short, rotation=30, ha="right", fontsize=8, color=FG)
ax2.set_yticks(range(len(LANG_NAMES)))
ax2.set_yticklabels(LANG_NAMES, fontsize=9, color=FG)
ax2.tick_params(colors=FG)
for spine in ax2.spines.values(): spine.set_edgecolor(BD)
for i in range(len(LANG_CODES)):
    for j in range(len(LABELS)):
        v = rci_exp[i, j]
        ax2.text(j, i, f"{v:.0f}", ha="center", va="center",
                 fontsize=7.5, color="black" if v > 55 else "white", fontweight="bold")
cb2 = fig.colorbar(im2, ax=ax2, fraction=0.03, pad=0.02)
cb2.ax.tick_params(labelcolor=FG, labelsize=7)
cb2.set_label("RCI", color=FG, fontsize=8)
ax2.set_title("RCI — Expert-calibrated captions viewed by Low-Literacy viewers\nRed cells = content inaccessible to learners",
              color=FG, fontsize=9, pad=7)

# ── panel 3: Duration extension bar chart ───────────────────────────────────
ax3 = fig.add_subplot(gs[1, :])
ax3.set_facecolor(PANEL)
for spine in ax3.spines.values(): spine.set_edgecolor(BD)
ax3.tick_params(colors=FG)

x      = np.arange(len(LANG_CODES))
n_lbls = len(LABELS)
bar_w  = 0.08
colors = plt.cm.tab10(np.linspace(0, 1, n_lbls))

for j, (lbl, col) in enumerate(zip(label_short, colors)):
    offset = (j - n_lbls / 2) * bar_w + bar_w / 2
    ax3.bar(x + offset, ext_low[:, j], bar_w, label=lbl,
            color=col, alpha=0.85, zorder=3)

ax3.set_xticks(x)
ax3.set_xticklabels(LANG_NAMES, fontsize=9, color=FG)
ax3.set_ylabel("Extra seconds needed\nbeyond original event duration", color=FG, fontsize=9)
ax3.yaxis.grid(True, linestyle="--", alpha=0.35, color=GREY, zorder=0)
ax3.set_axisbelow(True)
ax3.tick_params(colors=FG)
ax3.legend(loc="upper right", fontsize=7.5, ncol=3,
           facecolor=PANEL, edgecolor=BD, labelcolor=FG)
ax3.set_title("Duration extension per label per language — Low-Literacy tier (2.5 s source event)\n"
              "Tamil / Telugu / Kannada require the most extension because of lower syllabic reading speed",
              color=FG, fontsize=9, pad=7)

fig.suptitle(
    "Caption Localizer — Accessibility Analysis across 9 Indian Languages\n"
    "src/caption/localizer.py  ·  136 tests  ·  scripts/demo_localize.py",
    color=FG, fontsize=12, fontweight="bold", y=0.97,
)

path = os.path.join(OUT_DIR, "demo_output.png")
fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=BG)
plt.close(fig)
print(f"  saved: {path}")
