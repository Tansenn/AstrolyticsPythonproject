"""
ml_window.py  -  the "ML INSIGHTS" window of the Astrolytics desktop app.

Four tabs
    1. HAZARD PREDICTOR   type an orbit (or load the selected asteroid) and get the
                          trained model's answer
    2. MODEL COMPARISON   the five models we trained and how they scored
    3. DATA INSIGHTS      charts from the cleaned NASA catalog (the EDA, live)
    4. ABOUT & LIMITS     what the model is, and what it is NOT

The chart functions (draw_model_comparison, draw_data_insights) only need a
Matplotlib Figure, so they can be tested without opening any window.

EDUCATIONAL TOOL - NOT A HAZARD WARNING SYSTEM.
"""

import threading
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from . import ml_service

MODEL_ORDER_COLORS = ("#5dd6ff", "#63e6b0", "#ffc857", "#ff6b76", "#b69cff")
GROUP_ORDER = ["Atira", "Aten", "Apollo", "Amor", "Other"]

# rounded orbit of 99942 Apophis, only to fill the form with an example
EXAMPLE_ORBIT = {"a": "0.922", "e": "0.191", "i": "3.34", "h": "19.09"}

ABOUT_TEXT = """WHAT THE MODEL DOES
A Random Forest (200 decision trees) was trained on 42,821 near-Earth asteroids from the NASA NeoWs catalog. It learns to imitate NASA's catalog flag "is_potentially_hazardous" from four numbers: semi-major axis, eccentricity, inclination and absolute magnitude H. The app builds extra features from them (perihelion, a radial gap to Earth's orbit, an "H <= 22" size rule) exactly as in training.

HOW GOOD IS IT?
On a test set the model never saw (8,565 asteroids, 6.4% hazardous): F1 0.58, recall 0.85, precision 0.44, ROC-AUC 0.97. Recall is high but precision is modest: out of every 100 asteroids it calls hazardous, about 56 are NOT flagged by NASA. Accuracy (92%) is misleading because 93.6% of asteroids are not hazardous.

WHY NOT BETTER?
NASA's label depends on the MOID (the closest distance between the asteroid's orbit and Earth's orbit). The catalog we collected does not contain the orbital angles needed to compute MOID, so our "radial gap" feature is only a rough stand-in. This caps every model near F1 0.6.

WHY H MATTERS SO MUCH
Without absolute magnitude H (size) the F1 score falls from about 0.55-0.58 to about 0.22-0.25 for every model. Size is half of NASA's rule (H <= 22), orbit distance is the other half.

OTHER LIMITS
- 43,000 of about 63,000 catalog objects were collected (partial crawl).
- The model imitates a classification rule. It does NOT predict an impact, and says nothing about the next close approach of a specific asteroid.
- Asteroids that were in the training data (most catalog objects) are predicted more confidently than a brand-new object would be.
- The sample records in the app (data/asteroids.json) are rounded demonstration values.

EDUCATIONAL TOOL - NOT A HAZARD WARNING SYSTEM."""


# ---------------------------------------------------------------------------
# Chart helpers (pure Matplotlib, testable without Tk)
# ---------------------------------------------------------------------------
def _style_axis(axis, colors, title, xlabel="", ylabel=""):
    axis.set_facecolor(colors["space"])
    axis.set_title(title, color=colors["text"], fontsize=10, pad=8)
    axis.set_xlabel(xlabel, color=colors["muted"], fontsize=8)
    axis.set_ylabel(ylabel, color=colors["muted"], fontsize=8)
    axis.tick_params(colors=colors["muted"], labelsize=8)
    for spine in axis.spines.values():
        spine.set_color(colors["line"])


def _message(figure, colors, text):
    figure.clear()
    figure.patch.set_facecolor(colors["panel"])
    figure.text(0.5, 0.5, text, ha="center", va="center",
                color=colors["muted"], fontsize=12)


def _style_legend(legend, colors):
    legend.get_frame().set_facecolor(colors["panel"])
    legend.get_frame().set_edgecolor(colors["line"])
    for text in legend.get_texts():
        text.set_color(colors["text"])


def draw_model_comparison(figure, table, ablation, colors):
    """Left: precision / recall / F1 per model. Right: F1 with and without H."""
    figure.clear()
    figure.patch.set_facecolor(colors["panel"])
    if table is None or len(table) == 0:
        _message(figure, colors, "Model results not found.\nRun: python main.py --full")
        return
    table = table.sort_values("f1", ascending=False).reset_index(drop=True)
    ax = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})

    positions = np.arange(len(table))
    width = 0.26
    for offset, (column, color) in enumerate(
            (("precision", "#5dd6ff"), ("recall", "#63e6b0"), ("f1", "#ffc857"))):
        ax[0].bar(positions + (offset - 1) * width, table[column], width,
                  color=color, label=column.upper() if column == "f1" else column.capitalize())
    _style_axis(ax[0], colors, "Test scores of the hazardous class (orbit + H)")
    ax[0].set_xticks(positions)
    ax[0].set_xticklabels([m.replace(" ", "\n") for m in table["model"]], fontsize=7)
    ax[0].set_ylim(0, 1.05)
    _style_legend(ax[0].legend(fontsize=7, loc="upper right"), colors)

    if ablation is not None and len(ablation) > 0:
        ablation = ablation.set_index("model").reindex(table["model"]).dropna()
        spots = np.arange(len(ablation))
        ax[1].barh(spots + 0.2, ablation["f1_orbit+H"], 0.38, color="#ffc857", label="with H")
        ax[1].barh(spots - 0.2, ablation["f1_orbit_only"], 0.38, color="#8194b8", label="orbit only")
        ax[1].set_yticks(spots)
        ax[1].set_yticklabels(ablation.index, fontsize=7)
        ax[1].invert_yaxis()
        _style_axis(ax[1], colors, "F1 with and without size (H)", "F1 score")
        _style_legend(ax[1].legend(fontsize=7, loc="lower right"), colors)
    else:
        _style_axis(ax[1], colors, "F1 with and without size (H)")
        ax[1].text(0.5, 0.5, "No ablation table", ha="center", va="center",
                   color=colors["muted"], transform=ax[1].transAxes)
    figure.tight_layout(pad=1.6)


def draw_data_insights(figure, df, importance, colors):
    """2 x 2 charts from the cleaned catalog (live version of the EDA)."""
    figure.clear()
    figure.patch.set_facecolor(colors["panel"])
    if df is None or len(df) == 0:
        _message(figure, colors, "data/ml_asteroid_catalog.csv not found.")
        return
    ax = figure.subplots(2, 2)
    target = "is_potentially_hazardous"

    # 1. class balance
    counts = df[target].value_counts().reindex([0, 1], fill_value=0)
    ax[0, 0].bar(["not hazardous", "hazardous"], counts.values, color=["#5dd6ff", "#ff6b76"])
    _style_axis(ax[0, 0], colors, "Class balance (very imbalanced)", ylabel="Asteroids")
    for position, value in enumerate(counts.values):
        ax[0, 0].text(position, value, format(int(value), ","), ha="center",
                      va="bottom", color=colors["text"], fontsize=8)

    # 2. H by class
    bins = np.linspace(df["absolute_magnitude_h"].min(), df["absolute_magnitude_h"].max(), 40)
    for label, color, name in ((0, "#5dd6ff", "not hazardous"), (1, "#ff6b76", "hazardous")):
        ax[0, 1].hist(df.loc[df[target] == label, "absolute_magnitude_h"], bins=bins,
                      density=True, alpha=0.6, color=color, label=name)
    ax[0, 1].axvline(22, color="white", linestyle="--", linewidth=1)
    _style_axis(ax[0, 1], colors, "Size: absolute magnitude H (dashed = 22)",
                "H (smaller = bigger asteroid)", "Density")
    _style_legend(ax[0, 1].legend(fontsize=7), colors)

    # 3. hazard rate by NEO group
    rate = (df.groupby("neo_group")[target].agg(["mean", "count"])
              .reindex([g for g in GROUP_ORDER if g in set(df["neo_group"])]))
    bars = ax[1, 0].bar(rate.index, 100 * rate["mean"], color="#ffc857")
    _style_axis(ax[1, 0], colors, "Hazardous share by orbit group (%)", ylabel="% hazardous")
    for bar, count in zip(bars, rate["count"]):
        ax[1, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                      "n=" + format(int(count), ","), ha="center", va="bottom",
                      color=colors["muted"], fontsize=7)

    # 4. feature importance of the trained model
    if importance:
        names = [pair[0] for pair in importance]
        values = [pair[1] for pair in importance]
        ax[1, 1].barh(names, values, color="#63e6b0")
        _style_axis(ax[1, 1], colors, "What the Random Forest relies on", "Importance")
    else:
        _style_axis(ax[1, 1], colors, "What the Random Forest relies on")
        ax[1, 1].text(0.5, 0.5, "Model not loaded", ha="center", va="center",
                      color=colors["muted"], transform=ax[1, 1].transAxes)
    figure.tight_layout(pad=1.6)


# ---------------------------------------------------------------------------
# The window
# ---------------------------------------------------------------------------
class MLInsightsWindow:
    def __init__(self, app, colors):
        self.app = app
        self.root = app.root
        self.colors = colors
        self.predictor = None
        self.catalog_df = None
        self.load_error = None
        self.charts_drawn = False

        self.window = tk.Toplevel(self.root)
        self.window.title("ML Insights | Astrolytics")
        self.window.configure(bg=colors["bg"])
        self.window.minsize(980, 620)
        app.center_window(self.window, 1120, 720)

        self._setup_styles()
        self._build_header()
        self._build_tabs()

        self.set_status("Loading the trained model...")
        threading.Thread(target=self._load_in_background, daemon=True).start()

    # ---------- window plumbing ----------
    def exists(self):
        try:
            return bool(self.window.winfo_exists())
        except tk.TclError:
            return False

    def lift(self):
        self.window.lift()

    def destroy(self):
        if self.exists():
            self.window.destroy()

    def set_status(self, text):
        if self.exists():
            self.status_var.set(text)

    def _later(self, callback, *args):
        try:
            self.root.after(0, callback, *args)
        except tk.TclError:
            pass

    def _setup_styles(self):
        c = self.colors
        style = ttk.Style(self.root)
        style.configure("Space.TNotebook", background=c["bg"], borderwidth=0)
        style.configure("Space.TNotebook.Tab", background=c["panel2"], foreground=c["muted"],
                        padding=(16, 8), font=("Segoe UI", 9, "bold"), borderwidth=0)
        style.map("Space.TNotebook.Tab",
                  background=[("selected", c["panel"])],
                  foreground=[("selected", c["accent"])])

    def _build_header(self):
        c = self.colors
        top = tk.Frame(self.window, bg=c["bg"])
        top.pack(fill="x", padx=18, pady=(12, 4))
        tk.Label(top, text="ML INSIGHTS", bg=c["bg"], fg=c["accent"],
                 font=("Segoe UI", 12, "bold")).pack(side="left")
        self.status_var = tk.StringVar(value="")
        tk.Label(top, textvariable=self.status_var, bg=c["bg"], fg=c["muted"],
                 font=("Segoe UI", 8)).pack(side="right")

    def _build_tabs(self):
        self.notebook = ttk.Notebook(self.window, style="Space.TNotebook")
        self.notebook.pack(fill="both", expand=True, padx=14, pady=(2, 8))
        c = self.colors
        self.tab_predict = tk.Frame(self.notebook, bg=c["panel"])
        self.tab_compare = tk.Frame(self.notebook, bg=c["panel"])
        self.tab_insights = tk.Frame(self.notebook, bg=c["panel"])
        self.tab_about = tk.Frame(self.notebook, bg=c["panel"])
        self.notebook.add(self.tab_predict, text="HAZARD PREDICTOR")
        self.notebook.add(self.tab_compare, text="MODEL COMPARISON")
        self.notebook.add(self.tab_insights, text="DATA INSIGHTS")
        self.notebook.add(self.tab_about, text="ABOUT & LIMITS")
        self._build_predict_tab()
        self._build_about_tab()
        self.compare_figure, self.compare_canvas = self._make_chart_area(self.tab_compare)
        self._build_compare_table()
        self.insight_figure, self.insight_canvas = self._make_chart_area(self.tab_insights)
        _message(self.compare_figure, c, "Loading...")
        _message(self.insight_figure, c, "Loading...")

    def _make_chart_area(self, parent):
        figure = Figure(figsize=(10, 5), dpi=100)
        canvas = FigureCanvasTkAgg(figure, master=parent)
        bar = tk.Frame(parent)
        bar.pack(side="bottom", fill="x")
        NavigationToolbar2Tk(canvas, bar)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=6)
        return figure, canvas

    # ---------- tab 1: predictor ----------
    def _build_predict_tab(self):
        c = self.colors
        tab = self.tab_predict
        tab.grid_columnconfigure(0, weight=0, minsize=340)
        tab.grid_columnconfigure(1, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        form = tk.Frame(tab, bg=c["panel"])
        form.grid(row=0, column=0, sticky="nsew", padx=(18, 8), pady=16)
        tk.Label(form, text="ORBIT AND SIZE", bg=c["panel"], fg=c["accent"],
                 font=("Segoe UI", 9, "bold")).grid(row=0, column=0, columnspan=2,
                                                    sticky="w", pady=(0, 8))
        self.var_a = tk.StringVar()
        self.var_e = tk.StringVar()
        self.var_i = tk.StringVar()
        self.var_h = tk.StringVar()
        fields = (
            ("Semi-major axis (AU)", self.var_a, "average distance from the Sun"),
            ("Eccentricity (0 to 0.99)", self.var_e, "how stretched the orbit is"),
            ("Inclination (degrees)", self.var_i, "tilt against Earth's orbit"),
            ("Absolute magnitude H", self.var_h, "brightness; smaller = bigger"),
        )
        for index, (label, variable, hint) in enumerate(fields):
            row = 1 + index * 2
            tk.Label(form, text=label, bg=c["panel"], fg=c["text"],
                     font=("Segoe UI", 9)).grid(row=row, column=0, sticky="w")
            tk.Label(form, text=hint, bg=c["panel"], fg=c["muted"],
                     font=("Segoe UI", 7)).grid(row=row + 1, column=0, sticky="w")
            tk.Entry(form, textvariable=variable, width=12, bg=c["field"], fg=c["text"],
                     insertbackground=c["text"], relief="flat",
                     highlightbackground=c["line"], highlightcolor=c["accent"],
                     highlightthickness=1, font=("Segoe UI", 10)).grid(
                row=row, column=1, rowspan=2, sticky="e", padx=(10, 0), pady=3)

        buttons = tk.Frame(form, bg=c["panel"])
        buttons.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(14, 0))
        buttons.grid_columnconfigure(0, weight=1)
        self.app.make_button(buttons, "PREDICT", self.predict_clicked, "primary").grid(
            row=0, column=0, sticky="ew", pady=3)
        self.app.make_button(buttons, "USE SELECTED ASTEROID", self.use_selected_clicked,
                             "secondary").grid(row=1, column=0, sticky="ew", pady=3)
        self.app.make_button(buttons, "FILL EXAMPLE ORBIT", self.fill_example_clicked,
                             "ghost").grid(row=2, column=0, sticky="ew", pady=3)

        result = tk.Frame(tab, bg=c["panel2"], highlightbackground=c["line"],
                          highlightthickness=1)
        result.grid(row=0, column=1, sticky="nsew", padx=(8, 18), pady=16)
        tk.Label(result, text="MODEL RESULT", bg=c["panel2"], fg=c["accent"],
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=16, pady=(12, 4))
        self.verdict_var = tk.StringVar(value="Enter an orbit and press PREDICT.")
        self.verdict_label = tk.Label(result, textvariable=self.verdict_var, bg=c["panel2"],
                                      fg=c["text"], font=("Segoe UI", 15, "bold"),
                                      wraplength=560, justify="left")
        self.verdict_label.pack(anchor="w", padx=16, pady=(4, 8))
        self.bar_canvas = tk.Canvas(result, height=26, bg=c["field"], highlightthickness=0)
        self.bar_canvas.pack(fill="x", padx=16, pady=(0, 10))
        self.detail_var = tk.StringVar(value="")
        tk.Label(result, textvariable=self.detail_var, bg=c["panel2"], fg=c["text"],
                 font=("Segoe UI", 9), justify="left", wraplength=560).pack(
            anchor="w", padx=16, pady=(0, 10))
        tk.Label(result,
                 text=("The model imitates NASA's catalog flag from orbit and size.\n"
                       "It is NOT an impact prediction. Educational tool only."),
                 bg=c["panel2"], fg=c["muted"], font=("Segoe UI", 8),
                 justify="left").pack(side="bottom", anchor="w", padx=16, pady=12)

    def fill_example_clicked(self):
        self.var_a.set(EXAMPLE_ORBIT["a"])
        self.var_e.set(EXAMPLE_ORBIT["e"])
        self.var_i.set(EXAMPLE_ORBIT["i"])
        self.var_h.set(EXAMPLE_ORBIT["h"])
        self.set_status("Example orbit filled in (rounded Apophis values).")

    def use_selected_clicked(self):
        if self.predictor is None:
            messagebox.showinfo("ML Insights", "The model is still loading.", parent=self.window)
            return
        selected = self.app.selected_id
        asteroid = self.app.manager.find_by_id(selected) if selected else None
        if asteroid is None:
            messagebox.showinfo(
                "ML Insights", "Select an asteroid in the main table first.", parent=self.window)
            return
        try:
            info = self.predictor.lookup(asteroid.asteroid_id, asteroid.name)
        except ml_service.MLUnavailable as error:
            messagebox.showerror("ML Insights", str(error), parent=self.window)
            return
        if info is None:
            messagebox.showinfo(
                "ML Insights",
                asteroid.name + " is not in the NASA catalog file, so its orbit numbers are "
                "unknown. Type the four numbers by hand.", parent=self.window)
            return
        self.var_a.set(format(info["semi_major_axis_au"], ".4f"))
        self.var_e.set(format(info["eccentricity"], ".4f"))
        self.var_i.set(format(info["inclination_deg"], ".3f"))
        self.var_h.set(format(info["absolute_magnitude_h"], ".2f"))
        self.predict_clicked(nasa_flag=info["nasa_flag"], name=info["name"])

    def predict_clicked(self, nasa_flag=None, name=None):
        # the PREDICT button calls this with no arguments; "USE SELECTED ASTEROID"
        # passes the NASA flag and the name so the result can show them
        if self.load_error:
            messagebox.showerror("ML Insights", self.load_error, parent=self.window)
            return
        if self.predictor is None:
            messagebox.showinfo("ML Insights", "The model is still loading.", parent=self.window)
            return
        ok, result = ml_service.check_orbit_inputs(
            self.var_a.get(), self.var_e.get(), self.var_i.get(), self.var_h.get())
        if not ok:
            messagebox.showerror("Check the numbers", result, parent=self.window)
            return
        prediction = self.predictor.predict(*result)
        self._show_prediction(prediction, nasa_flag, name)

    def _show_prediction(self, prediction, nasa_flag, name):
        c = self.colors
        probability = prediction["probability"]
        hazardous = prediction["label"] == 1
        if hazardous:
            self.verdict_var.set("Model: POTENTIALLY HAZARDOUS (%.0f%%)" % (100 * probability))
            self.verdict_label.configure(fg=c["large"])
        else:
            self.verdict_var.set("Model: not potentially hazardous (%.0f%%)" % (100 * probability))
            self.verdict_label.configure(fg=c["small"])

        self.bar_canvas.update_idletasks()
        width = max(self.bar_canvas.winfo_width(), 100)
        self.bar_canvas.delete("all")
        fill = c["large"] if hazardous else c["small"]
        self.bar_canvas.create_rectangle(0, 0, width * probability, 30, fill=fill, width=0)
        self.bar_canvas.create_line(width * 0.5, 0, width * 0.5, 30, fill=c["text"], dash=(3, 3))

        lines = []
        if name:
            lines.append("Asteroid: " + name)
        lines.append("Probability of the hazardous class: %.1f%%  (decision threshold 50%%)"
                     % (100 * probability))
        lines.append("Orbit group: %s    Perihelion: %.3f AU    Aphelion: %.3f AU"
                     % (prediction["group"], prediction["perihelion_au"],
                        prediction["aphelion_au"]))
        lines.append("Size rule H <= 22: " + ("yes" if prediction["h_le_22"] else "no"))
        if nasa_flag is not None:
            agree = (nasa_flag == prediction["label"])
            lines.append("NASA catalog flag: " + ("hazardous" if nasa_flag else "not hazardous")
                         + ("  (model agrees)" if agree else "  (model DISAGREES)"))
            lines.append("Note: catalog asteroids were mostly part of the training data.")
        self.detail_var.set("\n".join(lines))
        self.set_status("Prediction done.")

    # ---------- tab 2 table ----------
    def _build_compare_table(self):
        frame = tk.Frame(self.tab_compare, bg=self.colors["panel"])
        frame.pack(side="bottom", fill="x", padx=10, pady=(0, 6))
        columns = ("model", "f1", "precision", "recall", "roc_auc", "pr_auc", "accuracy")
        self.compare_tree = ttk.Treeview(frame, columns=columns, show="headings", height=5,
                                         style="Space.Treeview")
        for column in columns:
            self.compare_tree.heading(column, text=column.upper().replace("_", "-"))
            self.compare_tree.column(column, width=120 if column == "model" else 80,
                                     anchor="w" if column == "model" else "e")
        self.compare_tree.pack(fill="x")

    # ---------- tab 4: about ----------
    def _build_about_tab(self):
        c = self.colors
        text = tk.Text(self.tab_about, wrap="word", bg=c["panel"], fg=c["text"],
                       relief="flat", font=("Segoe UI", 10), padx=18, pady=14,
                       insertbackground=c["text"])
        scroll = ttk.Scrollbar(self.tab_about, orient="vertical", command=text.yview,
                               style="Space.Vertical.TScrollbar")
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        text.insert("1.0", ABOUT_TEXT)
        text.configure(state="disabled")

    # ---------- background loading ----------
    def _load_in_background(self):
        try:
            predictor = ml_service.load_predictor()
        except ml_service.MLUnavailable as error:
            self._later(self._load_failed, str(error))
            return
        except Exception as error:      # never let the thread die silently
            self._later(self._load_failed, "Unexpected error: " + str(error))
            return
        frame = ml_service.load_clean_catalog()
        compare = ml_service.load_comparison_table(True)
        ablation = ml_service.load_ablation_table()
        self._later(self._load_done, predictor, frame, compare, ablation)

    def _load_failed(self, message):
        self.load_error = message
        self.set_status("Model could not be loaded.")
        if self.exists():
            messagebox.showerror("ML Insights", message, parent=self.window)
            draw_data_insights(self.insight_figure, None, [], self.colors)
            self.insight_canvas.draw_idle()

    def _load_done(self, predictor, frame, compare, ablation):
        if not self.exists():
            return
        self.predictor = predictor
        self.catalog_df = frame
        draw_model_comparison(self.compare_figure, compare, ablation, self.colors)
        self.compare_canvas.draw_idle()
        draw_data_insights(self.insight_figure, frame, predictor.feature_importance(), self.colors)
        self.insight_canvas.draw_idle()
        if compare is not None:
            for _, row in compare.sort_values("f1", ascending=False).iterrows():
                self.compare_tree.insert("", "end", values=(
                    row["model"], "%.3f" % row["f1"], "%.3f" % row["precision"],
                    "%.3f" % row["recall"], "%.3f" % row["roc_auc"],
                    "%.3f" % row["pr_auc"], "%.3f" % row["accuracy"]))
        scores = predictor.card["test_scores"]
        self.set_status("Model ready: %s, test F1 %.2f, recall %.2f"
                        % (predictor.card["model"], scores["f1"], scores["recall"]))
