from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main():
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    model_names = [
        "Модель 1\n(Logistic Regression)",
        "Модель 2\n(MLP)",
        "Модель 3\n(CNN)"
    ]
    test_accuracies = [69.70, 77.12, 94.55]
    test_f1_scores = [67.36, 75.43, 94.44]

    positions = np.arange(len(model_names))
    bar_width = 0.35

    figure, axis = plt.subplots(figsize=(9, 5))
    accuracy_bars = axis.bar(
        positions - bar_width / 2, test_accuracies, bar_width, label="Test Accuracy (%)", color="#4C72B0"
    )
    f1_bars = axis.bar(
        positions + bar_width / 2, test_f1_scores, bar_width, label="Test Macro F1 (%)", color="#55A868"
    )

    axis.set_ylabel("Відсоток (%)")
    axis.set_title("Порівняння моделей на датасеті Sign Language MNIST")
    axis.set_xticks(positions)
    axis.set_xticklabels(model_names)
    axis.set_ylim(0, 108)
    axis.grid(axis="y", linestyle="--", alpha=0.6)
    axis.legend()

    for bar in accuracy_bars:
        height = bar.get_height()
        axis.annotate(
            f"{height:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontweight="bold"
        )

    for bar in f1_bars:
        height = bar.get_height()
        axis.annotate(
            f"{height:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontweight="bold"
        )

    plt.tight_layout()
    save_path = results_dir / "models_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Порівняльний графік збережено у: {save_path}")
    plt.show()


if __name__ == "__main__":
    main()
