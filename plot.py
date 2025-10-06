# PEFT method comparison column chart
# Requirements: matplotlib (and optionally numpy, but not required)

import matplotlib.pyplot as plt
import numpy as np

# Labels in the exact order you provided
groups = [
    "100 images/Species(47K pairs)",
    "200 images/Species(88.5K pairs)",
    "400 images/Species(161K pairs)",
    # "800 images/Species, all caps(282K pairs)",
    # "400 images/Species, 1 caps(17K pairs)",
    # "400 images/Species, 5 caps(78K pairs)",
    # "400 images/Species, all caps(161K pairs)",
    # "LoRA on both Visual and Text",
    # "LoRA on Visual and Bitfit on Text",
    # "LoRA on Visual only",
]
title = "Number of Images per Species Comparison"
# mAP values
base = np.array([0.623, 0.626, 0.667])
novel = np.array([0.413, 0.392, 0.469])

# WildCLIP reference lines
wildclip_base = 0.60
wildclip_novel = 0.49

# X positions and bar width
x = np.arange(len(groups))
width = 0.40

# Figure
plt.figure(figsize=(11, 6))

# Bars (Base = blue, Novel = orange)
bars_base = plt.bar(x - width/2, base, width, label="Base mAP", color="tab:blue", alpha=0.95)
bars_novel = plt.bar(x + width/2, novel, width, label="Novel mAP", color="tab:orange", alpha=0.95)

# Dotted WildCLIP lines (matching colors)
plt.axhline(wildclip_base, linestyle="dotted", color="tab:blue", linewidth=2,
            label="WildCLIP Base (0.60)")
plt.axhline(wildclip_novel, linestyle="dotted", color="tab:orange", linewidth=2,
            label="WildCLIP Novel (0.49)")

# Axis labels, ticks, title
plt.xticks(x, groups, rotation=12, ha="right")
plt.ylabel("mAP (Event Level)")
plt.ylim(0, 0.75)
plt.title(title)

# Annotate each bar with its value
def annotate(bars):
    for b in bars:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width()/2, h + 0.012, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=10)

annotate(bars_base)
annotate(bars_novel)

plt.legend(
    loc="upper left",          # anchor position relative to plot
    bbox_to_anchor=(1.02, 1),  # x=1.02 (a bit outside the axes), y=1 (top aligned)
    borderaxespad=0
)
plt.tight_layout()

# Save outputs (choose what you need)
plt.savefig(f"new_plots/{title.replace('/', '_')}.png", dpi=300)
# plt.savefig("Image number comparison.pdf")  # uncomment if you also want a PDF

# Show on screen (optional)
# plt.show()