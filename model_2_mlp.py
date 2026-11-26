import copy
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from data_utils import load_sign_language_data


class SignLanguageMLP(nn.Module):
    def __init__(self, input_features=784, num_classes=24):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, features):
        return self.network(features)


def plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies, filename):
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    epochs = range(1, len(train_losses) + 1)
    figure, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(12, 4))

    loss_ax.plot(epochs, train_losses, label="Train Loss")
    loss_ax.plot(epochs, val_losses, label="Validation Loss")
    loss_ax.set_title("Loss (MLP)")
    loss_ax.set_xlabel("Епоха")
    loss_ax.legend()

    acc_ax.plot(epochs, train_accuracies, label="Train Accuracy")
    acc_ax.plot(epochs, val_accuracies, label="Validation Accuracy")
    acc_ax.set_title("Accuracy (MLP)")
    acc_ax.set_xlabel("Епоха")
    acc_ax.legend()

    plt.tight_layout()
    save_path = results_dir / filename
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Графік збережено у: {save_path}")
    plt.show()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Використовується пристрій: {device}")

    train_pixels, train_labels, test_pixels, test_labels = load_sign_language_data()

    # Ділимо train на навчальну (80%) та валідаційну (20%) вибірки
    train_x, val_x, train_y, val_y = train_test_split(
        train_pixels, train_labels, test_size=0.2, random_state=42, stratify=train_labels
    )

    train_dataset = TensorDataset(torch.tensor(train_x), torch.tensor(train_y, dtype=torch.long))
    val_dataset = TensorDataset(torch.tensor(val_x), torch.tensor(val_y, dtype=torch.long))
    test_dataset = TensorDataset(torch.tensor(test_pixels), torch.tensor(test_labels, dtype=torch.long))

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    model = SignLanguageMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)

    max_epochs = 30
    patience = 4
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    best_model_weights = copy.deepcopy(model.state_dict())

    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    print("Навчання Моделі 2 (MLP)...")
    for epoch in range(1, max_epochs + 1):
        # Фаза навчання
        model.train()
        running_train_loss = 0.0
        correct_train = 0
        total_train = 0

        for batch_features, batch_labels in train_loader:
            batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)

            optimizer.zero_grad()
            outputs = model(batch_features)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * batch_features.size(0)
            predicted = outputs.argmax(dim=1)
            correct_train += (predicted == batch_labels).sum().item()
            total_train += batch_labels.size(0)

        epoch_train_loss = running_train_loss / total_train
        epoch_train_acc = correct_train / total_train

        # Фаза валідації
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for batch_features, batch_labels in val_loader:
                batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)
                outputs = model(batch_features)
                loss = criterion(outputs, batch_labels)

                running_val_loss += loss.item() * batch_features.size(0)
                predicted = outputs.argmax(dim=1)
                correct_val += (predicted == batch_labels).sum().item()
                total_val += batch_labels.size(0)

        epoch_val_loss = running_val_loss / total_val
        epoch_val_acc = correct_val / total_val

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        train_accuracies.append(epoch_train_acc)
        val_accuracies.append(epoch_val_acc)

        print(
            f"Епоха {epoch:02d}/{max_epochs} | "
            f"Train Loss: {epoch_train_loss:.4f}, Acc: {epoch_train_acc * 100:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f}, Acc: {epoch_val_acc * 100:.2f}%"
        )

        # Перевірка Early Stopping
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Рання зупинка на епосі {epoch} (валідація перестала покращуватися).")
                break

    # Завантаження найкращих ваг та перевірка на тестовому наборі
    model.load_state_dict(best_model_weights)
    model.eval()

    all_predictions = []
    with torch.no_grad():
        for batch_features, _ in test_loader:
            batch_features = batch_features.to(device)
            outputs = model(batch_features)
            all_predictions.extend(outputs.argmax(dim=1).cpu().numpy())

    test_accuracy = accuracy_score(test_labels, all_predictions)
    test_f1 = f1_score(test_labels, all_predictions, average="macro")

    print("-" * 40)
    print("Модель 2 (MLP)")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test Macro F1: {test_f1 * 100:.2f}%")
    print("-" * 40)

    plot_training_history(
        train_losses, val_losses, train_accuracies, val_accuracies,
        filename="mlp_training_curves.png"
    )


if __name__ == "__main__":
    main()
