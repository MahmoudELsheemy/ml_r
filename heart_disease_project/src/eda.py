"""
Exploratory Data Analysis for the Heart Disease dataset.
Generates figures saved to outputs/figures/.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from preprocessing import load_and_prepare, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET

sns.set_style("whitegrid")
FIG_DIR = "outputs/figures"


def plot_target_distribution(df):
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[TARGET].value_counts().sort_index()
    labels = ["No Heart Disease (0)", "Heart Disease (1)"]
    ax.bar(labels, counts.values, color=["#4C72B0", "#C44E52"])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 50, f"{v}\n({v/counts.sum()*100:.1f}%)", ha="center")
    ax.set_title("Target Class Distribution")
    ax.set_ylabel("Number of Patients")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/01_target_distribution.png", dpi=150)
    plt.close()


def plot_numeric_distributions(df):
    cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    n = len(cols)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(4 * ((n + 1) // 2), 7))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        sns.histplot(data=df, x=col, hue=TARGET, kde=True, ax=axes[i],
                     palette=["#4C72B0", "#C44E52"], element="step", common_norm=False)
        axes[i].set_title(col)
    for j in range(len(cols), len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/02_numeric_distributions.png", dpi=150)
    plt.close()


def plot_correlation_heatmap(df):
    cols = [c for c in NUMERIC_FEATURES if c in df.columns] + [TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/03_correlation_heatmap.png", dpi=150)
    plt.close()


def plot_categorical_rates(df):
    cols = [c for c in CATEGORICAL_FEATURES if c in df.columns and df[c].nunique() <= 10]
    n = len(cols)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    axes = axes.flatten()
    overall_rate = df[TARGET].mean()
    for i, col in enumerate(cols):
        rates = df.groupby(col)[TARGET].mean().sort_values()
        axes[i].barh(rates.index.astype(str), rates.values, color="#55A868")
        axes[i].axvline(overall_rate, color="black", linestyle="--", linewidth=1,
                         label=f"Overall rate ({overall_rate:.2f})")
        axes[i].set_title(f"Heart Disease Rate by {col}")
        axes[i].set_xlabel("Rate")
        axes[i].legend(fontsize=7)
    for j in range(len(cols), len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/04_categorical_rates.png", dpi=150)
    plt.close()


def run_eda():
    _, _, df = load_and_prepare()
    plot_target_distribution(df)
    plot_numeric_distributions(df)
    plot_correlation_heatmap(df)
    plot_categorical_rates(df)
    print("EDA figures saved to", FIG_DIR)


if __name__ == "__main__":
    run_eda()
