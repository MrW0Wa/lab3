from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

import plots


root = Path(__file__).resolve().parent
tables = root / "tables"
tables.mkdir(exist_ok=True)


def save(frame, name):
    frame.to_csv(tables / (name + ".csv"), index=False)


def summary(frame):
    stats = frame.describe().T
    stats["count"] = stats["count"].astype(int)
    stats["range"] = stats["max"] - stats["min"]
    stats["iqr"] = stats["75%"] - stats["25%"]
    return stats.rename(columns={"50%": "median"}).rename_axis("feature").reset_index()


def make_samples(rng):
    a = rng.normal(0, 1, 1000)
    b = rng.uniform(-3, 3, 1000)
    c = np.r_[rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)]
    rng.shuffle(c)
    return pd.DataFrame({"A": a, "B": b, "C": c})


def resample_petals(x, rng, repeats=1000):
    draws = rng.choice(x, size=(repeats, len(x)), replace=True)
    return pd.DataFrame({
        "mean":   draws.mean(axis=1),
        "median": np.median(draws, axis=1),
    })


def main():
    rng = np.random.default_rng(67)
    samples = make_samples(rng)
    save(samples, "samples")

    data = load_iris(as_frame=True)
    iris = data.data.copy()
    features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    iris.columns = features
    iris["species"] = data.target_names[data.target]
    save(iris, "iris")
    print(iris.head().to_string(index=False))
    print("размер", iris.shape)
    info = pd.DataFrame({"тип": iris.dtypes.astype(str), "пропуски": iris.isna().sum()})
    print(info)
    counts = iris.groupby("species").size()
    print(counts)

    for name, frame, column in [
        ("samples_stats", samples, "std"),
        ("iris_stats", iris[features], "iqr"),
    ]:
        stats = summary(frame)
        save(stats, name)
        print(stats.round(4).to_string(index=False))
        print("максимум", column, stats.loc[stats[column].idxmax(), "feature"])

    print("число значений от -0.5 до 0.5", samples.abs().le(0.5).sum().to_dict())
    ordered = np.sort(samples["A"])
    print("начало ряда", ordered[:5])
    print("конец ряда", ordered[-5:])

    lengths = {s: group.petal_length.to_numpy() for s, group in iris.groupby("species")}
    by_species = summary(pd.DataFrame(lengths)).rename(columns={"feature": "species"})
    save(by_species, "petals")
    print(by_species.round(4).to_string(index=False))

    plots.histograms(samples)
    plots.species_counts(counts)
    plots.boxes(lengths)
    plots.scatter(iris)

    corr = iris[features].corr(method="pearson")
    save(corr.rename_axis("feature").reset_index(), "correlation")
    plots.heatmap(corr)
    pairs = [(a, b, corr.loc[a, b]) for a, b in combinations(features, 2)]
    pairs.sort(key=lambda pair: abs(pair[2]), reverse=True)
    ranked = pd.DataFrame(pairs, columns=["first", "second", "r"])
    save(ranked, "pairs")
    print(ranked.to_string(index=False))
    print("самая сильная связь", *pairs[0])
    for species, group in iris.groupby("species"):
        r = group["petal_length"].corr(group["petal_width"])
        print("корреляция длины и ширины лепестка", species, round(r, 4))

    plots.ecdf(samples.items(), "выборки A, B и C", "значение", "samples_ecdf")
    plots.ecdf(lengths.items(), "длина лепестка по видам", "длина лепестка, см", "iris_ecdf", 4)
    rows = []
    for species, x in lengths.items():
        m = np.median(x)
        count = np.count_nonzero(x <= 4)
        rows.append({
            "species": species,
            "n": len(x),
            "count_le_4": count,
            "share_le_4": count / len(x),
            "median": m,
            "F_left":   np.mean(x < m),
            "F_median": np.mean(x <= m),
        })
    fractions = pd.DataFrame(rows)
    save(fractions, "fractions")
    print(fractions.to_string(index=False))

    x = lengths["virginica"]
    estimates = resample_petals(x, rng)
    save(estimates, "bootstrap")
    print("исходные среднее и медиана", x.mean(), np.median(x))
    print(summary(estimates).round(6).to_string(index=False))
    plots.bootstrap(estimates, x.mean(), np.median(x))


if __name__ == "__main__":
    main()
