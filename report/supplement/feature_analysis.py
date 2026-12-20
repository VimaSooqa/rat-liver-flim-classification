from hashlib import md5
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

report = Path(__file__).resolve().parents[1]
root = report.parent
raw = root / "data/raw/liver_FLIM_data.csv"
if md5(raw.read_bytes()).hexdigest() != "888942b184b435425c3dc95ba054fb14":
    raise ValueError("The input differs from the original FLIM export.")

features = ["a1", "a2", "a3", "t2", "t3", "tm"]
symbols = ["$%s_%s$" % tuple(name) for name in features]
models = ["kNN", "Logistic Regression", "Additive Spline", "RBF Logistic", "Random Forest"]
short_names = ["$k$NN", "Linear logistic", "Additive spline", "RBF logistic", "Random forest"]
schemes = ["Cell", "Field", "Prefix"]
palette = ["#214FA2", "#087C60", "#AA332F"]
ink = "#142F48"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#93A4B5", "text.color": ink, "axes.labelcolor": ink,
                     "xtick.color": ink, "ytick.color": ink, "legend.frameon": False})


def save(fig, name):
    fig.savefig(report / "figures" / (name + ".png"), dpi=250, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def table(name, rows):
    (report / "tables" / (name + ".tex")).write_text(
        "\n".join(rows + [r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8"
    )


def one_attribute():
    scores = pd.read_csv(root / "results/metrics/extended_ablation_results.csv")
    singles = scores.loc[scores.Features == 1]
    matrix = singles.pivot(index=["Scheme", "Model"], columns="Subset", values="Balanced Accuracy")
    index = pd.MultiIndex.from_product([schemes, models])
    values = matrix.loc[index, ["Only " + k for k in features]].to_numpy().reshape(3, 5, 6) * 100
    assert len(singles) == 90 and np.isfinite(values).all()
    rows = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
            "Split & Classifier & " + " & ".join(symbols) + r" \\"]
    for scheme, block in zip(schemes, values):
        rows.append(r"\midrule")
        for i, row in enumerate(block):
            cells = [f"{v:.2f}" for v in row]
            best = row.argmax()
            cells[best] = r"\textbf{" + cells[best] + "}"
            rows.append(" & ".join([scheme if i == 0 else "", short_names[i], *cells]) + r" \\")
    table("one_attribute", rows)

    means = values.mean(axis=1)
    fig, ax = plt.subplots(figsize=(9.0, 3.35), layout="constrained")
    y = np.arange(6)
    ax.axvline(100 / 3, ls="--", lw=1.2, color="#728395")
    for j, (name, marker, color) in enumerate(zip(schemes, ["o", "s", "D"], palette)):
        ax.scatter(means[j], y + (j-1)*.24, color=color, marker=marker, label=name, s=42, zorder=3)
    for i, mean in enumerate(means[-1]):
        ax.text(58.7, y[i], f"{mean:.2f}", color=palette[2], ha="right", va="center", fontsize=10)
    ax.set(yticks=y, yticklabels=symbols, xlim=(32,59.2), ylim=(5.57,-.6),
           xlabel="Mean balanced accuracy across five classifiers (%)", xticks=[33.3333, 36, 40, 44, 48, 52, 56],
           xticklabels=["33.33", "36", "40", "44", "48", "52", "56"])
    ax.grid(axis="x", color="#DFE6EF", lw=.65)
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(.5, .99), borderaxespad=0)
    save(fig, "one_attribute")


def dimension():
    x = pd.read_csv(raw)[features]
    pca = PCA(n_components=6).fit(StandardScaler().fit_transform(x))
    eig = pca.explained_variance_
    share = pca.explained_variance_ratio_
    rank = np.arange(1, len(eig)+1)
    broken = np.cumsum((1/rank)[::-1])[::-1] / len(eig)
    ratio = eig[0] / eig
    dims = [int(sum(share >= 1/len(eig))), int(np.cumprod(share >= broken).sum()), int(sum(ratio <= 10))]
    assert dims == [2, 2, 4]
    rows = [r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"PC & Eigenvalue & Share (\%) & Cumulative (\%) & Broken stick (\%) & $\lambda_1/\lambda_j$ \\",
            r"\midrule"]
    for j, e, p, a, b, q in zip(rank, eig, share, np.cumsum(share), broken, ratio):
        rows.append(f"{j} & {e:.4f} & {100*p:.2f} & {100*a:.2f} & {100*b:.2f} & {q:.2f}" + r" \\")
    table("pca_spectrum", rows)
    fig, ax = plt.subplots(figsize=(9.0, 3.6), layout="constrained")
    ax.grid(axis="y", color="#DFE6EF", lw=.7)
    ax.set_axisbelow(True)
    ax.plot(rank, eig, "-o", lw=2.3, markersize=6.5, color=palette[0], label="Observed eigenvalues", zorder=4)
    ax.plot(rank, broken * eig.sum(), "--s", lw=1.6, markersize=5, mfc="white",
            color=palette[1], label="Broken stick")
    ax.axhline(eig.mean(), color=palette[2], lw=1.55, ls=(0,(5,3)), label="Kaiser")
    ax.axhline(eig[0]/10, color="#66409B", lw=1.9, ls=":", label="Condition limit (10)")
    ax.set(xticks=rank, xticklabels=[f"PC{j}" for j in rank], xlim=(.76,6.24),
           ylabel="Eigenvalue", ylim=(-.06,3.38), yticks=np.arange(0,3.5,.5))
    ax.legend(loc="upper right", ncol=2, fontsize=10, columnspacing=1.25)
    save(fig, "pca_spectrum")


if __name__ == "__main__":
    one_attribute()
    dimension()
