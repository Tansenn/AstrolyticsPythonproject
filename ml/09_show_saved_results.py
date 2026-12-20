"""
09_show_saved_results.py  -  collect and show the pictures that already exist.

Run:  python 09_show_saved_results.py          (add --show to open the pictures)

The quick start of main.py does not retrain all five models (that takes about 4
minutes). This step instead
    1. copies EVERY picture in ml/results/ into <project>/figures/ (same sub-folders)
    2. with --show: opens the most important saved ones (model comparison, the
       preprocessing experiments, the Random Forest) so they can be explained.
"""

import os
import shutil
import sys

import matplotlib
import matplotlib.image as mpimg

from common import FIGURES_FOLDER, RESULTS_FOLDER, _open_with_system_viewer

SHOW = "--show" in sys.argv
KEY_PICTURES = [
    "with_H/comparison_bars.png",
    "with_H/comparison_curves.png",
    "with_H/random_forest_confusion.png",
    "with_H/random_forest_importance.png",
    "preprocessing/preprocessing_trials.png",
]

# 1. copy everything into figures/
copied = 0
for folder, _, files in os.walk(RESULTS_FOLDER):
    for name in files:
        if name.lower().endswith(".png"):
            source = os.path.join(folder, name)
            target = os.path.join(FIGURES_FOLDER, os.path.relpath(source, RESULTS_FOLDER))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copy2(source, target)
            copied += 1
print("Copied %d pictures into %s" % (copied, FIGURES_FOLDER))

# 2. show the key ones
if SHOW:
    import matplotlib.pyplot as plt
    window_ok = matplotlib.get_backend().lower() not in (
        "agg", "pdf", "svg", "ps", "cairo", "pgf", "template")
    for relative in KEY_PICTURES:
        path = os.path.join(RESULTS_FOLDER, relative)
        if not os.path.exists(path):
            continue
        print("\nShowing", relative)
        if window_ok:
            fig = plt.figure(figsize=(11, 6))
            plt.imshow(mpimg.imread(path))
            plt.axis("off")
            plt.tight_layout()
            print("(close the window to continue)")
            plt.show()
            plt.close(fig)
        else:
            _open_with_system_viewer(path)
            input("Press Enter here for the next picture... ")
