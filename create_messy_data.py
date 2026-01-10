import pandas as pd
import numpy as np

# Load the clean dataset
try:
    df = pd.read_csv('data/hf_titanic.csv')
    print("Loaded Original Shape:", df.shape)

    # 1. Add Missing Values
    # Randomly set 10% of Age to NaN
    mask = np.random.random(len(df)) < 0.1
    if 'age' in df.columns:
        df.loc[mask, 'age'] = np.nan
    
    # Randomly set 5% of Fare to NaN
    mask = np.random.random(len(df)) < 0.05
    if 'fare' in df.columns:
        df.loc[mask, 'fare'] = np.nan

    # Randomly set 10% of Embarked to NaN
    mask = np.random.random(len(df)) < 0.1
    if 'embarked' in df.columns:
        df.loc[mask, 'embarked'] = np.nan
        
    # 2. Add Duplicates
    # Duplicate random 50 rows
    duplicates = df.sample(n=50, random_state=42)
    df = pd.concat([df, duplicates], ignore_index=True)

    # 3. Add Outliers
    # Set a few huge Fares
    outlier_indices = np.random.choice(df.index, 5, replace=False)
    if 'fare' in df.columns:
        df.loc[outlier_indices, 'fare'] = df.loc[outlier_indices, 'fare'] * 10
    
    # Set a few huge Ages
    outlier_indices_age = np.random.choice(df.index, 5, replace=False)
    if 'age' in df.columns:
        df.loc[outlier_indices_age, 'age'] = 200

    print("Created Messy Shape:", df.shape)
    print("Missing values:\n", df.isnull().sum())
    
    df.to_csv('data/hf_titanic_messy.csv', index=False)
    print("Saved to data/hf_titanic_messy.csv")
except Exception as e:
    print(f"Error: {e}")
