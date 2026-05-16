"""Generate visual assets for the caption localizer PR.

Run: python scripts/generate_pr_assets.py
Outputs three PNG files to assets/caption/
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "caption")
os.makedirs(OUT_DIR, exist_ok=True)

# ── colour palette ──────────────────────────────────────────────────────────
BLUE     = "#2563EB"
INDIGO   = "#4F46E5"
TEAL     = "#0D9488"
AMBER    = "#D97706"
RED      = "#DC2626"
GREEN    = "#16A34A"
GREY_BG  = "#F1F5F9"
GREY_BD  = "#94A3B8"
WHITE    = "#FFFFFF"
DARK     = "#1E293B"


# ── 1. Pipeline architecture ────────────────────────────────────────────────

def make_pipeline():
    fig, ax = plt.subplots(figsize=(14, 4))
    fig.patch.set_facecolor(GREY_BG)
    ax.set_facecolor(GREY_BG)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4)
    ax.axis("off")

    modules = [
        (1.0,  "Sound Event\nDetection\n(YAMNet)", BLUE,   "Goal 1\nPR #19"),
        (3.5,  "Visual Reaction\nDetection\n(MediaPipe)", INDIGO, "Goal 2\nPR #21"),
        (6.0,  "CC Decision\nEngine\n(Fusion)", TEAL,  "Goal 3\nPR #28"),
        (8.5,  "Caption\nLocalizer\n(This PR)", AMBER, "Goal 4\nThis PR"),
        (11.0, "SRT / SLS\nWriter\n(Output)", GREEN,  "Output\nPR #24"),
    ]

    box_w, box_h = 2.0, 1.6
    y_center = 2.0

    for x, label, color, tag in modules:
        rect = mpatches.FancyBboxPatch(
            (x - box_w / 2, y_center - box_h / 2),
            box_w, box_h,
            boxstyle="round,pad=0.12",
            facecolor=color, edgecolor=WHITE, linewidth=2,
            zorder=3,
        )
        ax.add_patch(rect)
        ax.text(x, y_center + 0.08, label, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color=WHITE, zorder=4,
                multialignment="center")
        ax.text(x, y_center - box_h / 2 - 0.28, tag, ha="center", va="top",
                fontsize=7, color=GREY_BD, multialignment="center")

    # arrows between boxes
    for i in range(len(modules) - 1):
        x_start = modules[i][0] + box_w / 2
        x_end   = modules[i + 1][0] - box_w / 2
        ax.annotate(
            "", xy=(x_end, y_center), xytext=(x_start, y_center),
            arrowprops=dict(arrowstyle="-|>", color=GREY_BD, lw=1.8),
            zorder=2,
        )

    # highlight "This PR" box with glow border
    highlight = mpatches.FancyBboxPatch(
        (8.5 - box_w / 2 - 0.06, y_center - box_h / 2 - 0.06),
        box_w + 0.12, box_h + 0.12,
        boxstyle="round,pad=0.12",
        facecolor="none", edgecolor=AMBER, linewidth=3,
        zorder=5, linestyle="--",
    )
    ax.add_patch(highlight)

    ax.text(7.0, 3.7, "Intelligent CC Pipeline — PlanetRead/Intelligent-cc-generation",
            ha="center", va="center", fontsize=11, fontweight="bold", color=DARK)

    fig.tight_layout(pad=0.4)
    path = os.path.join(OUT_DIR, "pipeline_architecture.png")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=GREY_BG)
    plt.close(fig)
    print(f"  saved: {path}")


# ── 2. Reading speed comparison (SPM by language & literacy) ─────────────────

def make_reading_speed():
    languages = ["English\n(WPM)", "Hindi", "Marathi", "Bengali", "Gujarati",
                 "Punjabi", "Kannada", "Telugu", "Tamil"]
    low_vals  = [130, 150, 145, 130, 145, 135, 110, 110, 100]
    std_vals  = [200, 240, 235, 200, 235, 210, 180, 180, 165]
    exp_vals  = [250, 320, 310, 280, 310, 290, 250, 250, 240]

    x = np.arange(len(languages))
    width = 0.26

    fig, ax = plt.subplots(figsize=(13, 5.5))
    fig.patch.set_facecolor(GREY_BG)
    ax.set_facecolor(GREY_BG)

    b1 = ax.bar(x - width, low_vals, width, label="Low-literacy",
                color=RED,   alpha=0.88, zorder=3)
    b2 = ax.bar(x,          std_vals, width, label="Standard",
                color=BLUE,  alpha=0.88, zorder=3)
    b3 = ax.bar(x + width,  exp_vals, width, label="Expert",
                color=GREEN, alpha=0.88, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(languages, fontsize=9)
    ax.set_ylabel("Reading units per minute\n(syllables for Indic, words for English)",
                  fontsize=9, color=DARK)
    ax.set_title(
        "Script-aware reading speed calibration — Caption Localizer\n"
        "Dravidian scripts (Kannada / Telugu / Tamil) are calibrated slower\n"
        "because their syllabic orthographies require more decoding per unit",
        fontsize=10, color=DARK, pad=10,
    )
    ax.legend(fontsize=9, framealpha=0.7)
    ax.set_ylim(0, 360)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    # annotate low-literacy Tamil as the most demanding
    ax.annotate(
        "Tamil: most complex\northography",
        xy=(x[-1] - width, low_vals[-1]),
        xytext=(x[-1] - width - 1.0, low_vals[-1] + 60),
        fontsize=8, color=RED, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.2),
    )

    fig.tight_layout(pad=0.8)
    path = os.path.join(OUT_DIR, "reading_speed_calibration.png")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=GREY_BG)
    plt.close(fig)
    print(f"  saved: {path}")


# ── 3. RCI heatmap across languages and labels ───────────────────────────────

def make_rci_heatmap():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.caption.localizer import CaptionSignal, LiteracyLevel, batch_localize_with_report

    EXPERT = LiteracyLevel.EXPERT

    labels = [
        "[temple bells]", "[baby crying]", "[phone ringing]",
        "[firecrackers]", "[crowd noise]", "[tabla]",
        "[thunder]", "[applause]", "[rain]", "[music]",
    ]
    langs = ["hi", "te", "ta", "kn", "bn", "mr", "gu", "pa"]
    lang_names = ["Hindi", "Telugu", "Tamil", "Kannada", "Bengali", "Marathi", "Gujarati", "Punjabi"]

    # Use a short event (0.8s) so the RCI is below 100 for complex labels/scripts
    signals = [CaptionSignal(lbl, 0.0, 0.8) for lbl in labels]
    matrix = []
    for lang in langs:
        captions, _ = batch_localize_with_report(signals, lang, EXPERT)
        matrix.append([c.rci for c in captions])

    data = np.array(matrix)   # shape: (langs, labels)

    fig, ax = plt.subplots(figsize=(13, 5.5))
    fig.patch.set_facecolor(GREY_BG)

    cmap = matplotlib.colormaps["RdYlGn"]
    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.strip("[]") for l in labels], rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(lang_names)))
    ax.set_yticklabels(lang_names, fontsize=9)

    for i in range(len(langs)):
        for j in range(len(labels)):
            val = data[i, j]
            color = "black" if val > 50 else "white"
            ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold")

    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("RCI (Reading Complexity Index)", fontsize=9)

    ax.set_title(
        "Reading Complexity Index — Expert-calibrated captions on 0.8 s events\n"
        "Values below 60 (red) flag captions that are too fast for low-literacy viewers",
        fontsize=10, color=DARK, pad=10,
    )

    fig.tight_layout(pad=0.8)
    path = os.path.join(OUT_DIR, "rci_heatmap.png")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=GREY_BG)
    plt.close(fig)
    print(f"  saved: {path}")


if __name__ == "__main__":
    print("Generating PR assets...")
    make_pipeline()
    make_reading_speed()
    make_rci_heatmap()
    print("Done.")
