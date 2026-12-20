from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


report = Path(__file__).resolve().parents[1]
source = report.parent / "results/metrics/oof_predictions.csv"
models = {
    "kNN": "kNN",
    "RBF Logistic": "RBF logistic",
    "Random Forest": "Random forest",
    "Additive Spline": "Additive spline",
    "Logistic Regression": "Linear logistic",
    "Dummy": "Majority class",
}
rows = pd.read_csv(source).query("Scheme == 'Prefix'").copy()
truth = rows["True class"]
fields = rows.groupby("name")
assert sorted(rows["Cell position"]) == list(range(9834))
assert fields.ngroups == 104 and fields["True class"].nunique().eq(1).all()
assert fields["Outer fold"].nunique().eq(1).all()
fibrosis = truth.eq("fibr")
positive_fields = fields["True class"].first().eq("fibr")
assert fibrosis.sum() == 3307 and positive_fields.sum() == 37

table = [
    r"\begin{tabular}{lrrrrrr}", r"\toprule",
    r" & \multicolumn{1}{c}{All classes} & \multicolumn{5}{c}{Fibrosis versus the other two labels} \\",
    r"\cmidrule(lr){2-2}\cmidrule(lr){3-7}",
    r"Classifier & Correct & Flags & True flags & False flags & Missed & Precision (\%) \\",
    r"\midrule",
]
workload = []
for key, label in models.items():
    predicted = rows[key]
    assert set(predicted) <= {"norma", "steat", "fibr"}
    flag = predicted.eq("fibr")
    tp = (flag & fibrosis).sum()
    fp = (flag & ~fibrosis).sum()
    fn = (~flag & fibrosis).sum()
    precision = f"{100 * tp / flag.sum():.2f}" if flag.any() else "---"
    correct = predicted.eq(truth).sum()
    counts = [correct, flag.sum(), tp, fp, fn]
    table.append(" & ".join([label, *[f"{v:,}" for v in counts], precision]) + r" \\")
    review = flag.groupby(rows["name"]).any()
    covered = (review & positive_fields).sum()
    workload.append((review.sum(), covered))
    print(label, counts, precision, "Fields selected and covered", review.sum(), covered)

table.extend([r"\bottomrule", r"\end{tabular}"])
(report / "tables/review_workload.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

both = rows["kNN"].eq("fibr") & rows["RBF Logistic"].eq("fibr")
print("True fibrosis flags shared by kNN and RBF", (both & fibrosis).sum())

fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.85), layout="constrained")
labels = list(models.values())[:-1]
y = np.arange(len(labels))
panels = [
    ("Fields sent for review", fields.ngroups, "#214FA2"),
    ("Fibrosis fields included", int(positive_fields.sum()), "#087C60"),
]
for j, (title, total, color) in enumerate(panels):
    ax = axes[j]
    counts = np.asarray(workload[:-1])[:, j]
    ax.barh(y, np.full(len(y), 100), height=.54, color="#E7EDF3")
    ax.barh(y, 100 * counts / total, height=.54, color=color)
    for i, count in enumerate(counts):
        ax.text(103, i, f"{count}/{total}", color="#142F48", va="center", fontsize=10)
    ax.set_yticks(y, labels if j == 0 else [""] * len(labels))
    ax.set_xlim(0, 125)
    ax.set_ylim(len(labels)-.5, -.5)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(title, fontsize=11, weight="bold", color="#142F48", x=.40, pad=9)
    ax.tick_params(length=0, labelsize=10, colors="#243E56")
    ax.spines[:].set_visible(False)
fig.savefig(report / "figures/review_workload.png", dpi=250, bbox_inches="tight", pad_inches=.06)
plt.close(fig)
