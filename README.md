# Linear Regression for Housing Price Prediction

## Overview
This project presents a complete Linear Regression analysis (both Simple and Multiple) to predict house prices based on various features. The objective is to demonstrate a clear end-to-end Machine Learning pipeline including data preprocessing, feature engineering, model training, evaluation, and interpretation, focusing on building a production-quality, reproducible workflow.

## Dataset
The project uses a standard `Housing.csv` dataset, which contains 545 instances of house sales including features such as:
- **Price**: Target variable (numerical)
- **Area**: House area in square feet
- **Bedrooms / Bathrooms / Stories**: Counts of respective rooms/levels
- **Mainroad / Guestroom / Basement / Hotwaterheating / Airconditioning**: Categorical/binary features
- **Parking**: Number of parking spots
- **Prefarea**: Whether the property is in a preferred neighborhood
- **Furnishingstatus**: Furnishing status (furnished, semi-furnished, unfurnished)

## Workflow
1. **Data Preprocessing**: We load the data, handle any potentially missing values (none in the dataset, but dynamic handling is present), and inspect raw types and descriptive statistics.
2. **Feature Engineering**: Categorical binary columns and multi-class columns are encoded using `pd.get_dummies(drop_first=True)` to prevent multicollinearity (dummy variable trap).
3. **Model Training**: We use an 80/20 train-test split (`random_state=42` for reproducibility) to run two models:
    - **Simple Linear Regression**: Predicting `price` using `area`.
    - **Multiple Linear Regression**: Predicting `price` with all available features.
4. **Evaluation**: Evaluated using Mean Absolute Error (MAE), Mean Squared Error (MSE), and $R^2$ Score.
5. **Visualization**: Saved visualizations for prediction errors and regression functions.

## Results

### Simple Linear Regression (Feature: `area`)
- **MAE**: 1474748.13
- **MSE**: 3675286604768.19
- **R² Score**: 0.2729
- **Interpretation**: Area alone explains ~27% of the variance in housing prices.

### Multiple Linear Regression (All Features)
- **MAE**: 970043.40
- **MSE**: 1754318687330.66
- **R² Score**: 0.6529
- **Interpretation**: Combining all features significantly improves predictions, explaining ~65.3% of house price variation.

*(Visualizations are generated correctly and saved to the `outputs/plots/` directory when the model is executed).*

## How to Run

1. Ensure you have Python installed. Then, install the expected dependencies:
```bash
pip install -r requirements.txt
```

2. Run the main processing script:
```bash
python src/model.py
```

3. View your generated plots inside `outputs/plots/` and the console outputs log at `outputs/metrics.txt`.

## Tech Stack
- **Python**: Core programming language
- **Pandas**: Data load and preprocessing component
- **Scikit-learn**: Estimator modeling (`LinearRegression`), `train_test_split`, and metrics
- **Matplotlib & Seaborn**: Data plotting and visualization pipelines

## Conceptual Coverage
- **Assumptions of Linear Regression**: Linear Regression assumes a linear relationship between features and the target, independence among observations, homoscedasticity (constant variance of residuals), and normally distributed residuals. Additionally, for Multiple Regression, it assumes little to no multicollinearity.
- **MAE vs MSE**: MAE (Mean Absolute Error) is the average of absolute differences between predictions and actuals, measuring an easily interpretable average error. MSE (Mean Squared Error) squares these differences before averaging, which more heavily penalizes large errors or outliers.
- **R² Score**: The coefficient of determination. An $R^2$ of 0.65 means 65% of the variance in the target (price) can be explained by our features.
- **Simple vs Multiple Regression**: Simple uses exactly 1 independent feature (e.g. area) restricting complexity, while Multiple unifies multiple columns to isolate each variable's independent effect onto the target.
- **Multicollinearity Basics**: This implies that some predictor variables are highly correlated with others. High correlation can make coefficients unstable and difficult to interpret (hence dropping the first column in one-hot encoded dummy variables).
