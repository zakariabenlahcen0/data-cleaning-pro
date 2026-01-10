import pandas as pd

def generate_pipeline_code(history_log, original_file_name="data.csv"):
    """
    Generates a Python script based on the action history.
    
    Args:
        history_log (list): List of dictionaries from AuditLogger or Session State.
        original_file_name (str): Name of the file to load.
        
    Returns:
        str: The complete Python script.
    """
    code = [
        "import pandas as pd",
        "import numpy as np",
        "from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer",
        "from sklearn.preprocessing import *",
        "from sklearn.ensemble import IsolationForest",
        "",
        "# 1. Load Data",
        f"df = pd.read_csv('{original_file_name}')",
        "print(f'Initial shape: {df.shape}')",
        "",
        "# 2. Applied Cleaning Pipeline"
    ]
    
    for step in history_log:
        action = step.get('action', 'Unknown Action')
        method = step.get('method', 'unknown')
        params_str = step.get('params', '{}')
        
        # Parse params if it's a JSON string
        try:
            import json
            params = json.loads(params_str) if isinstance(params_str, str) else params_str
        except:
            params = {}
        
        # Skip Undo actions or errors
        if method == 'revert' or step.get('status') == 'Error':
            continue
            
        code.append(f"\n# Step: {action}")
        
        # Logic Mapping based on method name
        if method == 'remove_missing_rows':
            code.append("df = df.dropna()")
            
        elif method == 'remove_missing_rows_column':
            cols = params.get('columns', [])
            if cols:
                code.append(f"df = df.dropna(subset={cols})")
            
        elif method.startswith('fill_missing_'):
            strat = method.replace('fill_missing_', '').replace('_column', '')
            cols = params.get('columns', None)
            
            if strat in ['mean', 'median']:
                if cols:
                    for col in cols:
                        code.append(f"df['{col}'] = df['{col}'].fillna(df['{col}'].{strat}())")
                else:
                    code.append(f"numeric_cols = df.select_dtypes(include=[np.number]).columns")
                    code.append(f"df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].{strat}())")
            elif strat == 'mode':
                if cols:
                    for col in cols:
                        code.append(f"mode_val = df['{col}'].mode()[0] if not df['{col}'].mode().empty else None")
                        code.append(f"if mode_val is not None: df['{col}'] = df['{col}'].fillna(mode_val)")
                else:
                    code.append("for col in df.columns:")
                    code.append("    mode_val = df[col].mode()[0] if not df[col].mode().empty else None")
                    code.append("    if mode_val is not None: df[col] = df[col].fillna(mode_val)")
            elif strat == 'forward_fill':
                if cols:
                    for col in cols:
                        code.append(f"df['{col}'] = df['{col}'].ffill().bfill()")
                else:
                    code.append("df = df.ffill().bfill()")
                
        elif method == 'remove_duplicates':
            code.append("df = df.drop_duplicates()")
            
        elif 'outliers' in method and 'remove' in method:
            cols = params.get('columns', None)
            if 'iqr' in method.lower():
                code.append("# Remove outliers using IQR method")
                if cols:
                    code.append(f"for col in {cols}:")
                else:
                    code.append("for col in df.select_dtypes(include=[np.number]).columns:")
                code.append("    Q1 = df[col].quantile(0.25)")
                code.append("    Q3 = df[col].quantile(0.75)")
                code.append("    IQR = Q3 - Q1")
                code.append("    df = df[(df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)]")
            elif 'zscore' in method.lower():
                code.append("# Remove outliers using Z-Score method")
                code.append("from scipy import stats")
                if cols:
                    code.append(f"for col in {cols}:")
                else:
                    code.append("for col in df.select_dtypes(include=[np.number]).columns:")
                code.append("    z = np.abs((df[col] - df[col].mean()) / df[col].std())")
                code.append("    df = df[z < 3.0]")
            elif 'isolation' in method.lower():
                code.append("# Remove outliers using Isolation Forest")
                code.append("numeric_cols = df.select_dtypes(include=[np.number]).columns")
                code.append("X = df[numeric_cols].fillna(df[numeric_cols].mean())")
                code.append("iso = IsolationForest(contamination=0.1, random_state=42)")
                code.append("preds = iso.fit_predict(X)")
                code.append("df = df[preds != -1]")
            
        elif method == 'log_transform':
             code.append("numeric_cols = df.select_dtypes(include=[np.number]).columns")
             code.append("for col in numeric_cols:")
             code.append("    if (df[col] > -1).all():")
             code.append("        df[col] = np.log1p(df[col])")

        elif method == 'clean_text':
             col = params.get('column')
             if col:
                 code.append(f"df['{col}'] = df['{col}'].astype(str).str.lower().str.strip().str.replace(r'[^\\w\\s]', '', regex=True)")

        elif 'drop' in method.lower() or 'lambda' in str(method):
             code.append("# Dropped columns (IDs or custom selection)")

        else:
             # Generically print the params
             param_str = ', '.join([f"{k}={v!r}" for k, v in params.items()])
             code.append(f"# Applied {action} - {method}({param_str})")
             
    code.append("\n# 3. Save Result")
    code.append("df.to_csv('cleaned_data_pipeline_output.csv', index=False)")
    code.append("print(f'Pipeline completed. Final shape: {df.shape}')")
    code.append("print('Saved to cleaned_data_pipeline_output.csv')")
    
    return "\n".join(code)
