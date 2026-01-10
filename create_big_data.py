import pandas as pd
import numpy as np
import random
import string

def generate_big_data(rows=200000):
    print(f"Generating {rows} rows...")
    
    # Generate random data
    ids = [f"ID_{i}" for i in range(rows)]
    user_ids = [f"USER_{random.randint(1000, 9999)}_{i}" for i in range(rows)]
    
    ages = np.random.normal(35, 10, rows)
    ages[::100] = np.nan # Add missing values
    
    salaries = np.random.normal(50000, 15000, rows)
    salaries[::500] = 10000000 # Add outliers
    
    categories = np.random.choice(['A', 'B', 'C', 'D', 'E'], rows)
    
    # Generate long text to increase file size
    descriptions = ["".join(random.choices(string.ascii_letters, k=100)) for _ in range(rows)]
    
    dates = pd.date_range(start='2020-01-01', periods=rows, freq='min').astype(str)
    
    df = pd.DataFrame({
        'Transaction_ID': ids,
        'User_Reference_Code': user_ids,
        'Age': ages,
        'Annual_Salary': salaries,
        'Category_Group': categories,
        'Detailed_Description': descriptions,
        'Event_Timestamp': dates
    })
    
    # Add a 'mixed' column for type conversion test (integers as strings)
    df['String_Numbers'] = np.random.randint(0, 100, rows).astype(str)
    
    path = 'data/big_dataset.csv'
    df.to_csv(path, index=False)
    
    file_size = df.memory_usage(deep=True).sum() / (1024 * 1024)
    print(f"Dataset generated at {path}")
    print(f"Estimated DataFrame memory usage: {file_size:.2f} MB")
    
if __name__ == "__main__":
    generate_big_data()
