from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go


plt.rcParams["axes.unicode_minus"] = False
folder = Path(__file__).resolve().parent / "figures"
folder.mkdir(exist_ok=True)
colors = ["#21689c", "#c65c21", "#218372"]


def png(fig, name):
    fig.savefig(folder / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def html(fig, name):
    fig.update_layout(template="plotly_white", font_size=15)
    fig.write_html(folder / (name + ".html"), include_plotlyjs=True)


def histograms(samples):
    edges = np.linspace(samples.min().min(), samples.max().max(), 21)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, layout="constrained")
    for ax, (name, x), color in zip(axes, samples.items(), colors):
        ax.hist(x, bins=edges, color=color, edgecolor="white")
        ax.axvline(x.mean(), color="#182231", lw=2, label="среднее")
        ax.axvline(x.median(), color="#e62566", ls="--", lw=2, label="медиана")
        ax.set(title=f"выборка {name}", xlabel="значение")
    axes[0].set_ylabel("число наблюдений")
    axes[0].legend(fontsize=9)
    fig.suptitle("распределения на общей сетке из 20 интервалов")
    png(fig, "histograms")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, n in zip(axes, [5, 15, 40]):
        ax.hist(samples.C, bins=n, range=(edges[0], edges[-1]), color=colors[2], edgecolor="white")
        ax.set(title=f"интервалов {n}", xlabel="значение", ylabel="число наблюдений")
    fig.suptitle("выборка C при разном числе интервалов")
    png(fig, "bins")


def species_counts(counts):
    labels = [f"{n} ({n / counts.sum():.1%})" for n in counts]
    title = "число цветков каждого вида"
    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    bars = ax.bar(counts.index, counts, color=colors, width=.6)
    ax.bar_label(bars, labels=labels, padding=4)
    ax.set(title=title, xlabel="вид", ylabel="число цветков", ylim=(0, 60))
    png(fig, "species")

    chart = go.Figure(go.Bar(x=counts.index.tolist(), y=counts.tolist(), marker_color=colors,
                             text=labels, textposition="outside"))
    chart.update_layout(title=title, xaxis_title="вид", yaxis_title="число цветков", yaxis_range=[0, 60])
    html(chart, "species")


def boxes(lengths):
    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    box = ax.boxplot(list(lengths.values()), whis=1.5, patch_artist=True, widths=.5,
                     medianprops={"color": "black", "linewidth": 2})
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(.55)
    ax.set_xticks([1, 2, 3], list(lengths))
    ax.set(title="длина лепестка по видам", xlabel="вид", ylabel="длина лепестка, см")
    png(fig, "boxes")


def scatter(iris):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    chart = go.Figure()
    for (name, group), color in zip(iris.groupby("species"), colors):
        x, y = group.petal_length, group.petal_width
        ax.scatter(x, y, label=name, color=color, alpha=.75, s=28)
        chart.add_scatter(x=x.tolist(), y=y.tolist(), mode="markers", name=name,
                          marker=dict(color=color, size=9, opacity=.75))
    title = "размеры лепестков ирисов"
    xlabel, ylabel = "длина, см", "ширина, см"
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.legend()
    png(fig, "scatter")
    chart.update_layout(title=title, xaxis_title=xlabel, yaxis_title=ylabel)
    html(chart, "scatter")


def heatmap(corr):
    labels = corr.columns.tolist()
    title = "корреляция Пирсона между измерениями"
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(4), labels, fontsize=9)
    ax.set_yticks(range(4), labels, fontsize=9)
    ax.set(title=title, xlabel="признак", ylabel="признак")
    for (i, j), r in np.ndenumerate(corr.to_numpy()):
        ax.text(j, i, f"{r:.2f}", ha="center", va="center", color="white" if abs(r) > .7 else "black")
    fig.colorbar(image, ax=ax, label="r")
    png(fig, "correlation")

    chart = go.Figure(go.Heatmap(x=labels, y=labels, z=corr.to_numpy().tolist(),
                                 zmin=-1, zmax=1, colorscale="RdBu_r",
                                 texttemplate="%{z:.2f}", colorbar_title="r"))
    chart.update_layout(title=title, xaxis_title="признак", yaxis_title="признак",
                        yaxis_autorange="reversed")
    html(chart, "correlation")


def ecdf(groups, title, xlabel, filename, threshold=None):
    groups = list(groups)
    left = min(min(x) for _, x in groups) - .2
    right = max(max(x) for _, x in groups) + .2
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.axhline(.5, color="grey", ls="--")
    for (name, values), color in zip(groups, colors):
        x, counts = np.unique(values, return_counts=True)
        y = counts.cumsum() / len(values)
        ax.step(np.r_[left, x, right], np.r_[0, y, 1], where="post", label=name, color=color)
        m = np.median(values)
        ax.axvline(m, color=color, ls=":", lw=1.4)
        ax.plot(m, np.mean(values <= m), "o", color=color)
    if threshold is not None:
        ax.axvline(threshold, color="black", ls="--", label="4 см")
    ax.set(title="эмпирическая функция распределения, " + title, xlim=(left, right),
           xlabel=xlabel, ylabel="накопленная доля", ylim=(-.015, 1.015), yticks=np.arange(11)/10)
    ax.grid(alpha=.2)
    ax.legend(loc="lower right")
    png(fig, filename)


def bootstrap(estimates, mean, median):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True, layout="constrained")
    bins = np.linspace(estimates.min().min()-.01, estimates.max().max()+.01, 26)
    for ax, col, label, value, color in zip(axes, estimates, ["среднее", "медиана"], [mean, median], colors):
        ax.hist(estimates[col], bins=bins, color=color, edgecolor="white")
        ax.axvline(value, ls="--", color="#201632", label=f"исходное значение {value:g}")
        ax.set(title=label, xlabel="длина лепестка, см", ylabel="число повторов")
        ax.legend(fontsize=9)
    fig.suptitle("бутстреп по 50 цветкам virginica, 1000 повторов")
    png(fig, "bootstrap")
