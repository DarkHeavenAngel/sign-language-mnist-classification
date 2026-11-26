import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from data_utils import ASL_LETTERS, load_sign_language_data


def show_sample_images(pixels, labels, count=5):
    figure, axes = plt.subplots(1, count, figsize=(12, 3))
    for index in range(count):
        image_matrix = pixels[index].reshape(28, 28)
        letter = ASL_LETTERS[labels[index]]
        axes[index].imshow(image_matrix, cmap="gray")
        axes[index].set_title(f"Літера: {letter}")
        axes[index].axis("off")

    plt.tight_layout()
    plt.show()


def main():
    print("Завантаження даних...")
    train_pixels, train_labels, test_pixels, test_labels = load_sign_language_data()

    # Показує перші 5 картинок
    show_sample_images(train_pixels, train_labels)

    print("Навчання Моделі 1 (Logistic Regression)...")
    baseline_model = LogisticRegression(max_iter=500)
    baseline_model.fit(train_pixels, train_labels)

    # Перевірка на тестовій вибірці
    test_predictions = baseline_model.predict(test_pixels)
    test_accuracy = accuracy_score(test_labels, test_predictions)
    test_f1 = f1_score(test_labels, test_predictions, average="macro")

    print("-" * 40)
    print(f"Модель 1 (Logistic Regression)")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test Macro F1: {test_f1 * 100:.2f}%")
    print("-" * 40)


if __name__ == "__main__":
    main()
