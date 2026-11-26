from pathlib import Path
import kagglehub
import numpy as np
import pandas as pd

# 24 літери американської жестової мови (без J та Z)
ASL_LETTERS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y"
]


def load_sign_language_data():
    dataset_directory = Path(kagglehub.dataset_download("datamunge/sign-language-mnist"))

    train_csv_path = next(dataset_directory.rglob("sign_mnist_train.csv"))
    test_csv_path = next(dataset_directory.rglob("sign_mnist_test.csv"))

    train_dataframe = pd.read_csv(train_csv_path)
    test_dataframe = pd.read_csv(test_csv_path)

    # Відокремлюємо мітки та нормалізуємо пікселі в діапазон [0.0, 1.0]
    train_labels = train_dataframe["label"].values
    train_pixels = train_dataframe.drop(columns=["label"]).values.astype(np.float32) / 255.0

    test_labels = test_dataframe["label"].values
    test_pixels = test_dataframe.drop(columns=["label"]).values.astype(np.float32) / 255.0

    # Зсуваємо мітки > 9 на одиницю вниз, щоб отримати індекси 0..23
    train_labels = np.where(train_labels > 9, train_labels - 1, train_labels)
    test_labels = np.where(test_labels > 9, test_labels - 1, test_labels)

    return train_pixels, train_labels, test_pixels, test_labels
