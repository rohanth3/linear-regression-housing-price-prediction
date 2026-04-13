import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

def main():
    # Setup paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH = os.path.join(BASE_DIR, 'data', 'Housing.csv')
    OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
    PLOTS_DIR = os.path.join(OUTPUTS_DIR, 'plots')
    
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    # Enable writing to metrics.txt
    metrics_file = open(os.path.join(OUTPUTS_DIR, 'metrics.txt'), 'w')
    
    def emit(text):
        print(text)
        metrics_file.write(text + '\n')
        
    emit("=== Linear Regression Project ===")
    
    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)
    
    emit("\n--- Data Inspection ---")
    emit(f"Shape: {df.shape}")
    
    import io
    buffer = io.StringIO()
    df.info(buf=buffer)
    emit(buffer.getvalue())
    emit("\nDescribe:")
    emit(df.describe().to_string())
    
    # Handle missing values
    null_counts = df.isnull().sum().sum()
    emit(f"\nTotal missing values: {null_counts}")
    if null_counts > 0:
        df = df.dropna()
        
    # Categorical encoding
    categorical_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea', 'furnishingstatus']
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    # Ensure boolean columns are converted to int
    for col in df_encoded.select_dtypes(include=['bool']).columns:
        df_encoded[col] = df_encoded[col].astype(int)
        
    emit("\n--- Feature Engineering ---")
    # Target is price
    y = df_encoded['price']
    X_multi = df_encoded.drop('price', axis=1)
    
    # For simple regression, use 'area'
    X_simple = df_encoded[['area']]
    
    emit(f"Features for Multiple Regression: {list(X_multi.columns)}")
    emit("Feature for Simple Regression: ['area']")
    
    # 3. Train-Test Split
    X_train_s, X_test_s, y_train, y_test = train_test_split(X_simple, y, test_size=0.2, random_state=42)
    X_train_m, X_test_m, _, _ = train_test_split(X_multi, y, test_size=0.2, random_state=42)
    
    # 4. Simple Linear Regression
    emit("\n--- Simple Linear Regression ('area' vs 'price') ---")
    model_simple = LinearRegression()
    model_simple.fit(X_train_s, y_train)
    y_pred_s = model_simple.predict(X_test_s)
    
    emit(f"Intercept: {model_simple.intercept_:.2f}")
    emit(f"Coefficient for 'area': {model_simple.coef_[0]:.2f}")
    emit("Interpretation: For every 1 unit increase in 'area', the 'price' increases by the coefficient value.")
    
    mae_s = mean_absolute_error(y_test, y_pred_s)
    mse_s = mean_squared_error(y_test, y_pred_s)
    r2_s = r2_score(y_test, y_pred_s)
    emit(f"MAE: {mae_s:.2f}")
    emit(f"MSE: {mse_s:.2f}")
    emit(f"R² Score: {r2_s:.4f}")
    
    # Simple Regression Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(X_test_s, y_test, color='blue', alpha=0.5, label='Actual Values')
    plt.plot(X_test_s, y_pred_s, color='red', label='Regression Line')
    plt.title('Simple Linear Regression: Price vs Area')
    plt.xlabel('Area')
    plt.ylabel('Price')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'simple_regression_line.png'))
    plt.close()
    
    # 5. Multiple Linear Regression
    emit("\n--- Multiple Linear Regression ---")
    model_multi = LinearRegression()
    model_multi.fit(X_train_m, y_train)
    y_pred_m = model_multi.predict(X_test_m)
    
    emit(f"Intercept: {model_multi.intercept_:.2f}")
    emit("Coefficients:")
    for col, coef in zip(X_train_m.columns, model_multi.coef_):
        emit(f"  {col}: {coef:.2f}")
    emit("Interpretation: The coefficients represent the expected change in 'price' for a 1-unit change in the respective feature, holding all other features constant.")
    
    mae_m = mean_absolute_error(y_test, y_pred_m)
    mse_m = mean_squared_error(y_test, y_pred_m)
    r2_m = r2_score(y_test, y_pred_m)
    emit(f"MAE: {mae_m:.2f}")
    emit(f"MSE: {mse_m:.2f}")
    emit(f"R² Score: {r2_m:.4f}")
    
    # Multiple Regression Actual vs Predicted Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred_m, color='green', alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.title('Multiple Regression: Actual vs Predicted Prices')
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'multiple_regression_actual_vs_predicted.png'))
    plt.close()
    
    metrics_file.close()
    print("\nModel training and evaluation successfully completed. Outputs saved in outputs/ directory.")

if __name__ == "__main__":
    main()
