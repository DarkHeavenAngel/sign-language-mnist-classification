from pathlib import Path
import kagglehub
import pandas as pd

# завантажує датасет у локальний кеш
dataset_directory = Path(kagglehub.dataset_download("datamunge/sign-language-mnist"))
print("Шлях до кешу датасету:", dataset_directory)

# шляхи до train та test CSV-файлів
train_csv_path = next(dataset_directory.rglob("sign_mnist_train.csv"))
test_csv_path = next(dataset_directory.rglob("sign_mnist_test.csv"))

# таблиці
train_dataframe = pd.read_csv(train_csv_path)
test_dataframe = pd.read_csv(test_csv_path)

print("Розмір train:", train_dataframe.shape)
print("Розмір test:", test_dataframe.shape)
