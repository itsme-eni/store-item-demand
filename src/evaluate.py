from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from model import DemandForecastNet
from preprocess import prepare_data


def regression_metrics(y_true, y_pred):
    """Return MAE, RMSE, and R^2 in a simple dictionary."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def evaluate_models():
    """Evaluate PyTorch model and Linear Regression baseline on same test split."""
    data = prepare_data(save_artifacts=False)

    model_checkpoint_path = Path("outputs") / "demand_model.pth"
    if not model_checkpoint_path.exists():
        raise FileNotFoundError(
            "Trained model not found. Please run 'python src/train.py' first."
        )

    checkpoint = torch.load(model_checkpoint_path, map_location="cpu")
    model = DemandForecastNet(input_size=checkpoint.get("input_size", data["input_size"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        pytorch_preds = model(data["X_test_tensor"]).cpu().numpy().reshape(-1)

    y_test = data["y_test"].reshape(-1)
    pytorch_scores = regression_metrics(y_test, pytorch_preds)

    baseline = LinearRegression()
    baseline.fit(data["X_train"], data["y_train"])
    baseline_preds = baseline.predict(data["X_test"])
    baseline_scores = regression_metrics(y_test, baseline_preds)

    print("\nModel Comparison:")
    print("PyTorch Neural Network:")
    print(f"MAE:  {pytorch_scores['MAE']:.4f}")
    print(f"RMSE: {pytorch_scores['RMSE']:.4f}")
    print(f"R²:   {pytorch_scores['R2']:.4f}")

    print("\nLinear Regression Baseline:")
    print(f"MAE:  {baseline_scores['MAE']:.4f}")
    print(f"RMSE: {baseline_scores['RMSE']:.4f}")
    print(f"R²:   {baseline_scores['R2']:.4f}")

    outputs_dir = Path("outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 7))
    plt.scatter(
        y_test,
        pytorch_preds,
        alpha=0.35,
        color="#ff6fb5",
        edgecolors="#ad1457",
        linewidths=0.2,
    )
    min_val = min(np.min(y_test), np.min(pytorch_preds))
    max_val = max(np.max(y_test), np.max(pytorch_preds))
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", linewidth=2, color="#c2185b")
    plt.title("Predicted vs Actual Daily Sales")
    plt.xlabel("Actual Sales")
    plt.ylabel("Predicted Sales")
    plt.grid(True, alpha=0.3, color="#f8bbd0")
    plt.tight_layout()

    pred_plot_path = outputs_dir / "predicted_vs_actual.png"
    plt.savefig(pred_plot_path)
    plt.close()
    print(f"Saved predicted-vs-actual plot to: {pred_plot_path}")


if __name__ == "__main__":
    evaluate_models()
