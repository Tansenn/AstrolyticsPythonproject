"""
main.py  -  THE ONE ENTRY POINT of Astrolytics.

    python main.py

does two things, in this order:
    PART 1  the machine-learning / data-science pipeline runs (cleaning, EDA,
            clustering, model training). Every picture pops up one by one and
            is saved in the  figures/  folder (and in ml/results/).
    PART 2  the Astrolytics desktop app opens and loads the model that part 1
            just trained (ML INSIGHTS button).

Options
    python main.py                  quick pipeline (about 1 minute + the time you
                                    take to close the pictures)
    python main.py --full           also trains and compares all 5 models (about 4 more minutes)
    python main.py --everything     full + the 33 preprocessing trials + the
                                    "without H" experiment (10-20 minutes)
    python main.py --no-show        do not pop up pictures, only save them
    python main.py --skip-ml        skip part 1, open the app straight away
"""

import argparse
import os
import subprocess
import sys
import time

PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))
ML_FOLDER = os.path.join(PROJECT_FOLDER, "ml")

MODEL_FILES = ["01_logistic_regression.py", "02_decision_tree.py", "03_random_forest.py",
               "04_gradient_boosting.py", "05_knn.py"]


def build_steps(mode):
    """List of (script, extra_flags, title, what_it_does) for the chosen mode."""
    steps = [
        ("00_data_cleaning_eda.py", [], "Data understanding and cleaning",
         "Reads the NASA catalog, finds the problems (placeholders, missing values), cleans it."),
        ("00c_eda_seaborn.py", [], "Exploratory data analysis (Seaborn)",
         "Distributions, orbit groups, correlation heatmap; saves the processed dataset."),
    ]
    if mode == "everything":
        steps.append(("00b_preprocessing_experiments.py", [], "Preprocessing trial and error",
                      "33 trials to pick the best scaler, features and imbalance handling."))
    if mode in ("full", "everything"):
        for file in MODEL_FILES:
            steps.append((file, [], "Train model: " + file[3:-3].replace("_", " "),
                          "Trains and tests this model on the same train/test split."))
        steps.append(("06_compare_models.py", [], "Compare the 5 models",
                      "Comparison table, bar chart and curves."))
    if mode == "everything":
        for file in MODEL_FILES:
            steps.append((file, ["--no-h"], "Orbit-only: " + file[3:-3].replace("_", " "),
                          "Same model without the size feature H."))
        steps.append(("06_compare_models.py", ["--no-h"], "Compare (orbit only)",
                      "Shows how much the size feature H matters."))
    steps += [
        ("08_orbit_clusters.py", [], "Unsupervised learning (K-Means)",
         "Looks for natural orbit groups without using the hazard label."),
        ("07_train_final_model.py", [], "Train and save the model for the app",
         "Random Forest, saved to models/ so the app can use it."),
        ("09_show_saved_results.py", [], "Model comparison pictures",
         "Copies all pictures to figures/ and shows the saved model comparison."),
    ]
    return steps


def run_pipeline(mode, show):
    steps = build_steps(mode)
    print("=" * 72)
    print("PART 1 of 2: MACHINE LEARNING PIPELINE  (mode: %s, %d steps)" % (mode, len(steps)))
    print("Pictures are saved in:", os.path.join(PROJECT_FOLDER, "figures"))
    if show:
        print("Close each picture window to continue to the next one.")
    print("=" * 72)
    failed = []
    started = time.time()
    for number, (script, flags, title, text) in enumerate(steps, start=1):
        print("\n[STEP %d/%d] %s\n    %s\n" % (number, len(steps), title, text), flush=True)
        command = [sys.executable, os.path.join(ML_FOLDER, script)] + flags
        if show and "--no-h" not in flags:
            command.append("--show")
        result = subprocess.run(command, cwd=ML_FOLDER)
        if result.returncode != 0:
            failed.append(script)
            print("\n!! Step failed: %s (the app will still open)" % script)
    minutes = (time.time() - started) / 60
    print("\n" + "=" * 72)
    print("PART 1 finished in %.1f minutes." % minutes)
    if failed:
        print("Steps that failed:", ", ".join(failed))
    print("=" * 72)
    return not failed


def run_app():
    print("\nPART 2 of 2: opening the Astrolytics desktop app...\n")
    try:
        from app.gui import main as start_gui
    except ImportError as error:
        print("Could not start the app:", error)
        print("Install the packages with:  python -m pip install -r requirements.txt")
        print("On Linux Tkinter may need:  sudo apt install python3-tk")
        sys.exit(1)
    start_gui()


def main():
    parser = argparse.ArgumentParser(description="Astrolytics: ML pipeline, then the desktop app.")
    parser.add_argument("--full", action="store_true", help="also train and compare all 5 models")
    parser.add_argument("--everything", action="store_true",
                        help="full + preprocessing trials + orbit-only experiment (slow)")
    parser.add_argument("--no-show", action="store_true", help="only save pictures, do not open them")
    parser.add_argument("--skip-ml", action="store_true", help="skip the ML pipeline, open the app")
    args = parser.parse_args()

    if not args.skip_ml:
        mode = "everything" if args.everything else "full" if args.full else "quick"
        run_pipeline(mode, show=not args.no_show)
    run_app()


if __name__ == "__main__":
    main()
