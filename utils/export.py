"""
Export Module for Data Cleaning Pro
Provides optimized export formats including Parquet, metadata JSON, and enhanced code generation.
"""

import pandas as pd
import json
from typing import Dict, List, Any, Optional
from datetime import datetime
import io


def export_parquet(df: pd.DataFrame) -> bytes:
    """
    Export DataFrame to Parquet format.
    
    Args:
        df: DataFrame to export
        
    Returns:
        Parquet file as bytes
    """
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False, compression='snappy')
    buffer.seek(0)
    return buffer.getvalue()


def export_metadata(profile: Dict[str, Any], schema: Optional[Dict[str, Any]], 
                   operations: List[Dict[str, Any]], df_info: Dict[str, Any]) -> str:
    """
    Export comprehensive metadata for reproducibility.
    
    Args:
        profile: Data profile dictionary
        schema: Validation schema dictionary
        operations: List of operations performed
        df_info: Basic DataFrame information
        
    Returns:
        JSON string with metadata
    """
    metadata = {
        'export_info': {
            'timestamp': datetime.now().isoformat(),
            'version': '1.0',
            'tool': 'Data Cleaning Pro - Educational Edition'
        },
        'data_info': df_info,
        'data_profile': profile,
        'validation_schema': schema if schema else None,
        'operations_log': operations,
        'summary': {
            'total_operations': len(operations),
            'ml_readiness_score': profile.get('ml_readiness_score', 0),
            'data_quality_score': _calculate_quality_score(profile)
        }
    }
    
    return json.dumps(metadata, indent=2, default=str)


def _calculate_quality_score(profile: Dict[str, Any]) -> float:
    """Calculate overall data quality score."""
    score = 100.0
    
    # Deduct for missing values
    missing_pct = profile.get('missing_analysis', {}).get('missing_percentage', 0)
    score -= min(missing_pct, 30)
    
    # Deduct for duplicates
    duplicate_pct = profile.get('duplicate_percentage', 0)
    score -= min(duplicate_pct * 0.5, 15)
    
    return max(0.0, min(100.0, score))


def export_schema_json(schema: Dict[str, Any]) -> str:
    """
    Export validation schema as JSON.
    
    Args:
        schema: Schema dictionary
        
    Returns:
        JSON string
    """
    return json.dumps(schema, indent=2, default=str)


def generate_enhanced_python_code(operations: List[Dict[str, Any]], 
                                 original_file: str = "data.csv",
                                 include_profiling: bool = True) -> str:
    """
    Generate enhanced Python code to reproduce cleaning pipeline.
    
    Args:
        operations: List of operations from audit log
        original_file: Name of the original data file
        include_profiling: Whether to include profiling code
        
    Returns:
        Python code as string
    """
    code_lines = [
        "\"\"\"",
        "Data Cleaning Pipeline",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "Tool: Data Cleaning Pro - Educational Edition",
        "\"\"\"",
        "",
        "import pandas as pd",
        "import numpy as np",
        "from sklearn.impute import SimpleImputer, KNNImputer",
        "from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler",
        "from sklearn.ensemble import IsolationForest",
        "",
        "# Configuration",
        f"INPUT_FILE = '{original_file}'",
        "OUTPUT_FILE = 'cleaned_data.csv'",
        "",
        "# Load data",
        "print('Loading data...')",
        "df = pd.read_csv(INPUT_FILE)",
        "print(f'Initial shape: {df.shape}')",
        "print(f'Initial memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB')",
        ""
    ]
    
    if include_profiling:
        code_lines.extend([
            "# Initial data profiling",
            "print('\\nInitial Data Profile:')",
            "print(f'Missing values: {df.isnull().sum().sum()}')",
            "print(f'Duplicates: {df.duplicated().sum()}')",
            "print(f'Data types: {df.dtypes.value_counts().to_dict()}')",
            ""
        ])
    
    code_lines.append("# Data cleaning pipeline")
    
    # Generate code for each operation
    for idx, op in enumerate(operations, 1):
        action = op.get('action', 'Unknown')
        method = op.get('method', 'unknown')
        params_str = op.get('params', '{}')
        
        # Parse params
        try:
            params = json.loads(params_str) if isinstance(params_str, str) else params_str
        except:
            params = {}
        
        # Skip undo operations
        if method == 'revert' or op.get('status') == 'Error':
            continue
        
        code_lines.append(f"\n# Step {idx}: {action}")
        
        # Generate specific code based on method
        if method == 'remove_missing_rows':
            code_lines.append("df = df.dropna()")
        
        elif method == 'remove_missing_rows_column':
            cols = params.get('columns', [])
            if cols:
                code_lines.append(f"df = df.dropna(subset={cols})")
        
        elif 'fill_missing' in method:
            cols = params.get('columns', None)
            strategy = method.replace('fill_missing_', '').replace('_column', '')
            
            if strategy in ['mean', 'median']:
                if cols:
                    for col in cols:
                        code_lines.append(f"df['{col}'] = df['{col}'].fillna(df['{col}'].{strategy}())")
                else:
                    code_lines.extend([
                        "numeric_cols = df.select_dtypes(include=[np.number]).columns",
                        f"df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].{strategy}())"
                    ])
            elif strategy == 'mode':
                if cols:
                    for col in cols:
                        code_lines.extend([
                            f"mode_val = df['{col}'].mode()[0] if not df['{col}'].mode().empty else None",
                            f"if mode_val is not None:",
                            f"    df['{col}'] = df['{col}'].fillna(mode_val)"
                        ])
                else:
                    code_lines.extend([
                        "for col in df.columns:",
                        "    mode_val = df[col].mode()[0] if not df[col].mode().empty else None",
                        "    if mode_val is not None:",
                        "        df[col] = df[col].fillna(mode_val)"
                    ])
            elif strategy == 'forward_fill':
                if cols:
                    for col in cols:
                        code_lines.append(f"df['{col}'] = df['{col}'].ffill().bfill()")
                else:
                    code_lines.append("df = df.ffill().bfill()")
        
        elif method == 'remove_duplicates':
            code_lines.append("df = df.drop_duplicates()")
        
        elif 'outliers' in method and 'remove' in method:
            cols = params.get('columns', None)
            if 'iqr' in method.lower():
                code_lines.append("# Remove outliers using IQR method")
                target = f"{cols}" if cols else "df.select_dtypes(include=[np.number]).columns"
                code_lines.extend([
                    f"for col in {target}:",
                    "    Q1 = df[col].quantile(0.25)",
                    "    Q3 = df[col].quantile(0.75)",
                    "    IQR = Q3 - Q1",
                    "    lower = Q1 - 1.5 * IQR",
                    "    upper = Q3 + 1.5 * IQR",
                    "    df = df[(df[col] >= lower) & (df[col] <= upper)]"
                ])
            elif 'zscore' in method.lower():
                code_lines.append("# Remove outliers using Z-Score")
                code_lines.append("from scipy import stats")
                target = f"{cols}" if cols else "df.select_dtypes(include=[np.number]).columns"
                code_lines.extend([
                    f"for col in {target}:",
                    "    z = np.abs((df[col] - df[col].mean()) / df[col].std())",
                    "    df = df[z < 3.0]"
                ])
        
        elif method == 'log_transform':
            code_lines.extend([
                "numeric_cols = df.select_dtypes(include=[np.number]).columns",
                "for col in numeric_cols:",
                "    if (df[col] > -1).all():",
                "        df[col] = np.log1p(df[col])"
            ])
        
        elif method == 'clean_text':
            col = params.get('column')
            if col:
                code_lines.append(f"df['{col}'] = df['{col}'].astype(str).str.lower().str.strip().str.replace(r'[^\\w\\s]', '', regex=True)")
        
        else:
            # Generic comment for unknown operations
            param_str = ', '.join([f"{k}={v!r}" for k, v in params.items()])
            code_lines.append(f"# Applied: {action} ({method})")
            if param_str:
                code_lines.append(f"# Parameters: {param_str}")
    
    # Final steps
    code_lines.extend([
        "",
        "# Save cleaned data",
        "print('\\nFinal Data Profile:')",
        "print(f'Final shape: {df.shape}')",
        "print(f'Missing values: {df.isnull().sum().sum()}')",
        "print(f'Duplicates: {df.duplicated().sum()}')",
        "print(f'Final memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB')",
        "",
        "df.to_csv(OUTPUT_FILE, index=False)",
        "print(f'\\nCleaned data saved to {OUTPUT_FILE}')"
    ])
    
    return "\n".join(code_lines)


def export_excel_with_sheets(df: pd.DataFrame, profile: Dict[str, Any], 
                             operations: List[Dict[str, Any]]) -> bytes:
    """
    Export data with multiple sheets including profile and operations.
    
    Args:
        df: Cleaned DataFrame
        profile: Data profile
        operations: Operations log
        
    Returns:
        Excel file as bytes
    """
    buffer = io.BytesIO()
    
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        # Main data
        df.to_excel(writer, sheet_name='Cleaned Data', index=False)
        
        # Profile summary
        if profile:
            profile_df = pd.DataFrame([
                {'Metric': 'Total Rows', 'Value': profile.get('basic_info', {}).get('rows', 0)},
                {'Metric': 'Total Columns', 'Value': profile.get('basic_info', {}).get('columns', 0)},
                {'Metric': 'Missing %', 'Value': f"{profile.get('missing_analysis', {}).get('missing_percentage', 0):.2f}%"},
                {'Metric': 'Duplicates %', 'Value': f"{profile.get('duplicate_percentage', 0):.2f}%"},
                {'Metric': 'ML Readiness Score', 'Value': f"{profile.get('ml_readiness_score', 0):.1f}/100"}
            ])
            profile_df.to_excel(writer, sheet_name='Profile Summary', index=False)
        
        # Operations log
        if operations:
            ops_df = pd.DataFrame(operations)
            if not ops_df.empty:
                ops_df.to_excel(writer, sheet_name='Operations Log', index=False)
    
    buffer.seek(0)
    return buffer.getvalue()
