import numpy as np

import mynn as nn
from mynn.utils.data import DataLoader


def build_model():
    return nn.Sequential(
        nn.Conv2D(3, 32, (3, 3), padding=1),
        nn.ReLU(),
        nn.Conv2D(32, 32, (3, 3), padding=1),
        nn.ReLU(),
        nn.MaxPool2d((2, 2)),
        nn.Conv2D(32, 64, (3, 3), padding=1),
        nn.ReLU(),
        nn.MaxPool2d((2, 2)),
        nn.Flatten(),
        nn.Dropout(0.3),
        nn.Linear(64 * 8 * 8, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 10),
    )


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with nn.no_grad():
        for x, labels in loader:
            logits = model(x)
            total_loss += float(criterion(logits, labels))
            preds = np.argmax(logits.data, axis=1)
            correct += int(np.sum(preds == labels))
            total += len(labels)
    return total_loss / len(loader), correct / total


def main():
    np.random.seed(0)

    (X_train_full, y_train_full), (X_test, y_test) = nn.load_cifar10(root="./data")
    (X_train, y_train), (X_val, y_val) = nn.split_dataset(
        X_train_full, y_train_full, val_ratio=0.2
    )

    train_loader = DataLoader(
        X_train, y_train, batch_size=128, shuffle=True, augment=True
    )
    val_loader = DataLoader(X_val, y_val, batch_size=64)
    test_loader = DataLoader(X_test, y_test, batch_size=64)

    model = build_model()
    epochs = 15
    optimizer = nn.AdamW(model.parameters(), lr=1e-3)
    scheduler = nn.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader))
    criterion = nn.CrossEntropyLoss()

    train_losses, val_losses, val_accs = [], [], []

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for x, labels in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += float(loss)
        train_loss = running / len(train_loader)
        train_losses.append(train_loss)

        val_loss, val_acc = evaluate(model, val_loader, criterion)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

    test_loss, test_acc = evaluate(model, test_loader, criterion)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")


if __name__ == "__main__":
    main()
