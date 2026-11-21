"""Generate combined comparison table and plots for all models."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import RESULTS_DIR


def main() -> None:
    with open(RESULTS_DIR / "classical_results.json", "r", encoding="utf-8") as f:
        classical = json.load(f)
    with open(RESULTS_DIR / "distilbert_results.json", "r", encoding="utf-8") as f:
        bert = json.load(f)

    all_models = classical["models"] + [bert["model_result"]]

    rows = []
    for m in all_models:
        tn, fp = m["confusion_matrix"][0]
        fn, tp = m["confusion_matrix"][1]
        rows.append(
            {
                "Modelis": m["model"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1": m["f1"],
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
                "Apmokymo laikas (s)": m["train_time_sec"],
                "Klasifikavimas (ms/laiskui)": m["inference_ms_per_email"],
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "comparison_table.csv", index=False)

    md_table = (
        df.to_markdown(index=False)
        if hasattr(df, "to_markdown")
        else df.to_string(index=False)
    )
    with open(RESULTS_DIR / "comparison_table.md", "w", encoding="utf-8") as f:
        f.write(md_table + "\n")

    print("=== BENDRA MODELIU PALYGINIMO LENTELE ===")
    print(df.to_string(index=False))

    # 1. F1 ir klasifikavimo laiko palyginimas
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.barplot(
        data=df,
        x="Modelis",
        y="F1",
        ax=axes[0],
        palette="Blues_d",
        hue="Modelis",
        legend=False,
    )
    axes[0].set_title("Modeliu F1 matas testavimo dalyje")
    axes[0].set_ylim(max(0.0, float(df["F1"].min()) - 0.05), 1.005)
    axes[0].tick_params(axis="x", rotation=25)
    for bar in axes[0].patches:
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.4f}",
            (bar.get_x() + bar.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    sns.barplot(
        data=df,
        x="Modelis",
        y="Klasifikavimas (ms/laiskui)",
        ax=axes[1],
        palette="Oranges_d",
        hue="Modelis",
        legend=False,
    )
    axes[1].set_title("Vidutinis klasifikavimo laikas (ms / laiskui)")
    axes[1].set_yscale("log")
    axes[1].tick_params(axis="x", rotation=25)
    for bar in axes[1].patches:
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.4f}",
            (bar.get_x() + bar.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "f1_and_speed_comparison.png", dpi=300)
    plt.close()

    # 2. Klaidu matricos visiems 5 modeliams
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))
    for ax, m in zip(axes, all_models):
        cm = np.array(m["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Teisetas (0)", "Phishing (1)"],
            yticklabels=["Teisetas (0)", "Phishing (1)"],
        )
        ax.set_title(m["model"], fontsize=10)
        ax.set_xlabel("Prognozuota")
        ax.set_ylabel("Tikroji")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=300)
    plt.close()

    # 3. DistilBERT nuostolio (loss) kreive
    loss_df = pd.DataFrame(bert["loss_history"])
    plt.figure(figsize=(6.5, 4.2))
    plt.plot(
        loss_df["epoch"],
        loss_df["train_loss"],
        marker="o",
        label="Mokymo nuostolis (Train loss)",
    )
    plt.plot(
        loss_df["epoch"],
        loss_df["val_loss"],
        marker="s",
        label="Validavimo nuostolis (Val loss)",
    )
    plt.title("DistilBERT apmokymo nuostolio (loss) kreive")
    plt.xlabel("Epocha")
    plt.ylabel("Nuostolis (Cross-Entropy Loss)")
    plt.xticks(loss_df["epoch"])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "distilbert_loss_curve.png", dpi=300)
    plt.close()

    print("\nIssaugoti failai aplanke results/:")
    print("- comparison_table.csv")
    print("- comparison_table.md")
    print("- f1_and_speed_comparison.png")
    print("- confusion_matrices.png")
    print("- distilbert_loss_curve.png")


if __name__ == "__main__":
    main()
