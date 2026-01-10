import pandas as pd
import numpy as np
import random

def generate_test_data(rows=1000):
    np.random.seed(42)
    
    # 1. Numeric with Missing Values (for Mean/Median/KNN/MICE)
    # Correlated with 'Target' to test smart imputers
    target = np.random.normal(50, 10, rows)
    num_missing = target * 2 + np.random.normal(0, 5, rows)
    # Add 20% missing values
    mask = np.random.random(rows) < 0.2
    num_missing[mask] = np.nan
    
    # 2. Time Series (for Forward Fill/Interpolate)
    dates = pd.date_range(start='2023-01-01', periods=rows, freq='D')
    ts_data = np.sin(np.linspace(0, 20, rows)) + np.random.normal(0, 0.1, rows)
    ts_data[10:20] = np.nan # Gap for interpolation
    ts_data[50:55] = np.nan
    
    # 3. Skewed Data (for Transformations)
    # Lognormal distribution
    skewed = np.random.lognormal(mean=2, sigma=1, size=rows)
    
    # 4. Outlier Data (for IQR/Z-Score/Isolation Forest)
    outliers = np.random.normal(100, 10, rows)
    # Add extreme outliers
    outliers[0] = 1000
    outliers[1] = -500
    outliers[rows-1] = 5000
    
    # 5. Categorical (for Encoding)
    # Low cardinality (One-Hot)
    cat_low = np.random.choice(['Red', 'Blue', 'Green'], rows)
    # High cardinality (Target/Label)
    cat_high = [f"City_{i%50}" for i in range(rows)]
    # Ordinal
    cat_ordinal = np.random.choice(['Low', 'Medium', 'High'], rows)
    
    # 6. Data for Discretization
    # Uniform distribution
    discretize_col = np.random.uniform(0, 100, rows)
    
    df = pd.DataFrame({
        'Date': dates,
        'Target': target,
        'Numeric_Missing': num_missing,
        'Time_Series': ts_data,
        'Skewed_Data': skewed,
        'With_Outliers': outliers,
        'Cat_Color': cat_low,
        'Cat_City': cat_high,
        'Cat_Level': cat_ordinal,
        'To_Bin': discretize_col
    })
    
    df.to_csv('data/comprehensive_test.csv', index=False)
    print("Generated data/comprehensive_test.csv")

if __name__ == "__main__":
    generate_test_data()
