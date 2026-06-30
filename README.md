# Store Item Demand Forecasting with PyTorch

End-to-end demand forecasting pipeline for daily retail item sales using tabular feature engineering and a PyTorch regression model.

## Project Summary
This project predicts daily unit sales at the store-item level and benchmarks a neural network against a linear baseline. The workflow covers data preparation, feature engineering, model training, and comparative evaluation with reproducible artifacts.

## Business Context
Accurate demand forecasts improve replenishment planning, reduce stockouts, and limit overstock costs. This project focuses on practical model performance for short-horizon retail planning.

## Dataset
- Source: Kaggle, Store Item Demand Forecasting Dataset
- Target: sales
- Expected local file: `data/retail_sales.csv`

## Tech Stack
- Python
- pandas
- NumPy
- scikit-learn
- PyTorch
- matplotlib

## Methodology
1. Load and profile raw data (shape, schema, missingness, summary stats)
2. Normalize column names and enforce datetime typing
3. Clean duplicates and impute missing values
4. Engineer calendar features: day_of_week, month, year, day, is_weekend
5. Build model matrix with one-hot encoding and standardized numeric features
6. Train/test split (80/20, random_state=42)
7. Train feed-forward neural network for regression
8. Evaluate against a Linear Regression baseline

## Pipeline Flow
```mermaid
flowchart LR
	A[Raw CSV<br/>data/retail_sales.csv] --> B[Load and Explore<br/>shape, schema, stats]
	B --> C[Clean Data<br/>normalize names, parse date,<br/>drop duplicates, fill missing]
	C --> D[Feature Engineering<br/>day_of_week, month, year,<br/>day, is_weekend]
	D --> E[Encode and Scale<br/>one-hot + StandardScaler]
	E --> F[Train/Test Split<br/>80/20, random_state=42]
	F --> G[PyTorch Tensors and DataLoaders]
	G --> H[Train DemandForecastNet]
	H --> I[Saved Artifacts<br/>demand_model.pth<br/>preprocessing_artifacts.joblib<br/>training_loss.png]
	F --> J[Linear Regression Baseline]
	H --> K[Evaluation<br/>MAE, RMSE, R2]
	J --> K
	K --> L[Comparison Report +<br/>predicted_vs_actual.png]
```

## Model Architecture
`DemandForecastNet` is a fully connected regression network:
- Linear(input_size, 64)
- ReLU
- Linear(64, 32)
- ReLU
- Linear(32, 1)

## Evaluation Metrics
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² (Coefficient of Determination)

## Results
| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| PyTorch Neural Network | 2.5564 | 3.2070 | 0.9543 |
| Linear Regression Baseline | 5.2028 | 6.7324 | 0.7985 |

The neural network outperforms the linear baseline on all evaluation metrics, with a substantial reduction in absolute and squared error.

## Project Structure
```text
src/
	preprocess.py   # Data loading, cleaning, feature engineering, split, tensors
	model.py        # DemandForecastNet definition
	train.py        # Training loop and loss curve export
	evaluate.py     # Test metrics, baseline comparison, prediction plot
outputs/
	demand_model.pth
	preprocessing_artifacts.joblib
	training_loss.png
	predicted_vs_actual.png
```

## Reproducibility
Run from project root:

```bash
pip install -r requirements.txt
python src/train.py
python src/evaluate.py
```

## Roadmap
- Hyperparameter optimization
- Lag and rolling-window features
- Time-aware validation strategy
- More robust error analysis by store and item segment
