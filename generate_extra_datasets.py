import pandas as pd
import numpy as np
import os

def create_dates_dataset():
    """Create a dataset with various messy date formats."""
    rows = 200
    data = {
        'id': range(rows),
        'clean_date': pd.date_range(start='2024-01-01', periods=rows, freq='D'),
        'messy_us_date': [f"{np.random.randint(1, 13)}/{np.random.randint(1, 29)}/2024" for _ in range(rows)],
        'messy_eu_date': [f"{np.random.randint(1, 29)}.{np.random.randint(1, 13)}.2024" for _ in range(rows)],
        'mixed_format': [
            "2024-01-01" if i % 3 == 0 else 
            "01/01/2024" if i % 3 == 1 else 
            "Jan 1, 2024" 
            for i in range(rows)
        ],
        'date_with_errors': [
            "2024-13-01" if i % 50 == 0 else # Invalid month
            "not a date" if i % 50 == 1 else 
            "2024-05-20" 
            for i in range(rows)
        ]
    }
    df = pd.DataFrame(data)
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/dates_test.csv', index=False)
    print("Created data/dates_test.csv")

def create_text_dataset():
    """Create a dataset with messy text for cleaning."""
    rows = 200
    data = {
        'id': range(rows),
        'messy_names': [
            "  John Doe  " if i % 2 == 0 else "jane_doe!!!" 
            for i in range(rows)
        ],
        'emails_with_noise': [
            "USER@Example.com" if i % 2 == 0 else "  contact@DOMAIN.net  " 
            for i in range(rows)
        ],
        'comments': [
            "Great product!!! #awesome" if i % 2 == 0 else 
            "BAD SERVICE :( 1234" 
            for i in range(rows)
        ]
    }
    df = pd.DataFrame(data)
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/text_test.csv', index=False)
    print("Created data/text_test.csv")

if __name__ == "__main__":
    create_dates_dataset()
    create_text_dataset()
