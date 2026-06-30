from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from model import DemandForecastNet
from preprocess import prepare_data


def train_model(epochs: int = 50, learning_rate: float = 0.001):
    """Train the PyTorch model and save model/plots to outputs/."""
    data = prepare_data()

    model = DemandForecastNet(input_size=data["input_size"])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    training_losses = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for X_batch, y_batch in data["train_loader"]:
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)

        epoch_loss = running_loss / len(data["train_loader"].dataset)
        training_losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{epochs} - Training Loss: {epoch_loss:.4f}")

    outputs_dir = Path("outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)

    model_path = outputs_dir / "demand_model.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": data["input_size"],
        },
        model_path,
    )
    print(f"Saved trained model to: {model_path}")

    plt.figure(figsize=(8, 5))
    plt.plot(
        range(1, epochs + 1),
        training_losses,
        marker="o",
        linewidth=2,
        color="#ff4fa3",
        markerfacecolor="#ff9ecf",
        markeredgecolor="#c2185b",
    )
    plt.title("PyTorch Training Loss Over Time")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3, color="#f8bbd0")
    plt.tight_layout()

    loss_plot_path = outputs_dir / "training_loss.png"
    plt.savefig(loss_plot_path)
    plt.close()
    print(f"Saved training loss plot to: {loss_plot_path}")


if __name__ == "__main__":
    train_model()
