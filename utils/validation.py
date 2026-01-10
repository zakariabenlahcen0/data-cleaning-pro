"""
Data Validation Module for Data Cleaning Pro
Provides schema learning, validation, and drift detection capabilities.
"""

import pandas as pd
import numpy as np
import json
from typing import Dict, List, Any, Optional, Set
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class DataValidator:
    """
    Schema-based data validation system.
    Learns schema from clean data and validates new data against it.
    """
    
    def __init__(self):
        """Initialize the DataValidator."""
        self.schema = None
        self.learned_at = None
        
    def learn_schema(self, df: pd.DataFrame) -> None:
        """
        Learn schema from clean data.
        
        Args:
            df: Clean DataFrame to learn schema from
        """
        schema = {
            'columns': {},
            'row_count': len(df),
            'learned_at': datetime.now().isoformat(),
            'metadata': {
                'total_columns': len(df.columns),
                'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
                'categorical_columns': len(df.select_dtypes(include=['object', 'category']).columns)
            }
        }
        
        for col in df.columns:
            col_schema = {
                'dtype': str(df[col].dtype),
                'nullable': bool(df[col].isnull().any()),
                'null_count': int(df[col].isnull().sum()),
                'null_percentage': float(df[col].isnull().sum() / len(df) * 100)
            }
            
            # Numeric column schema
            if pd.api.types.is_numeric_dtype(df[col]):
                col_data = df[col].dropna()
                if len(col_data) > 0:
                    col_schema.update({
                        'min': float(col_data.min()),
                        'max': float(col_data.max()),
                        'mean': float(col_data.mean()),
                        'std': float(col_data.std()),
                        'median': float(col_data.median())
                    })
            
            # Categorical column schema
            elif pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_categorical_dtype(df[col]):
                unique_values = df[col].dropna().unique()
                col_schema.update({
                    'unique_count': int(df[col].nunique()),
                    'unique_values': list(unique_values[:100]) if len(unique_values) <= 100 else None,  # Store if <= 100
                    'is_high_cardinality': len(unique_values) > 100,
                    'sample_values': list(unique_values[:10])  # Always store sample
                })
            
            # Datetime column schema
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                col_data = df[col].dropna()
                if len(col_data) > 0:
                    col_schema.update({
                        'min_date': str(col_data.min()),
                        'max_date': str(col_data.max())
                    })
            
            schema['columns'][col] = col_schema
        
        self.schema = schema
        self.learned_at = datetime.now()
        
    def validate(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate DataFrame against learned schema.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Validation result with errors and warnings
        """
        if self.schema is None:
            return {
                'valid': False,
                'errors': ['No schema learned yet. Please learn schema first.'],
                'warnings': [],
                'details': {}
            }
        
        errors = []
        warnings = []
        details = {}
        
        # Check column presence
        expected_cols = set(self.schema['columns'].keys())
        actual_cols = set(df.columns)
        
        missing_cols = expected_cols - actual_cols
        extra_cols = actual_cols - expected_cols
        
        if missing_cols:
            errors.append(f"Missing columns: {', '.join(missing_cols)}")
        
        if extra_cols:
            warnings.append(f"Extra columns found: {', '.join(extra_cols)}")
        
        # Validate each column
        for col in expected_cols.intersection(actual_cols):
            col_schema = self.schema['columns'][col]
            col_details = {}
            
            # Check dtype
            if str(df[col].dtype) != col_schema['dtype']:
                errors.append(f"Column '{col}': Expected dtype {col_schema['dtype']}, got {df[col].dtype}")
                col_details['dtype_mismatch'] = True
            
            # Check nullability
            has_nulls = df[col].isnull().any()
            if has_nulls and not col_schema['nullable']:
                warnings.append(f"Column '{col}': Contains null values but schema expects non-null")
                col_details['unexpected_nulls'] = True
            
            # Validate numeric columns
            if pd.api.types.is_numeric_dtype(df[col]) and 'min' in col_schema:
                col_data = df[col].dropna()
                if len(col_data) > 0:
                    if col_data.min() < col_schema['min']:
                        warnings.append(f"Column '{col}': Min value {col_data.min():.2f} below expected {col_schema['min']:.2f}")
                        col_details['min_violation'] = True
                    
                    if col_data.max() > col_schema['max']:
                        warnings.append(f"Column '{col}': Max value {col_data.max():.2f} above expected {col_schema['max']:.2f}")
                        col_details['max_violation'] = True
                    
                    # Check for significant distribution shift
                    mean_diff = abs(col_data.mean() - col_schema['mean'])
                    if mean_diff > 2 * col_schema.get('std', 0):
                        warnings.append(f"Column '{col}': Mean has shifted significantly")
                        col_details['distribution_shift'] = True
            
            # Validate categorical columns
            if (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_categorical_dtype(df[col])) and col_schema.get('unique_values'):
                expected_values = set(col_schema['unique_values'])
                actual_values = set(df[col].dropna().unique())
                new_values = actual_values - expected_values
                
                if new_values:
                    warnings.append(f"Column '{col}': New categorical values detected: {', '.join(map(str, list(new_values)[:5]))}")
                    col_details['new_values'] = list(new_values)
            
            if col_details:
                details[col] = col_details
        
        # Overall validation result
        valid = len(errors) == 0
        
        return {
            'valid': valid,
            'errors': errors,
            'warnings': warnings,
            'details': details,
            'summary': {
                'total_errors': len(errors),
                'total_warnings': len(warnings),
                'columns_validated': len(expected_cols.intersection(actual_cols)),
                'missing_columns': len(missing_cols),
                'extra_columns': len(extra_cols)
            }
        }
    
    def detect_drift(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Detect data drift from learned schema.
        
        Args:
            df: DataFrame to check for drift
            
        Returns:
            Drift detection results
        """
        if self.schema is None:
            return {'error': 'No schema learned yet'}
        
        drift_report = {
            'has_drift': False,
            'drift_columns': [],
            'drift_details': {}
        }
        
        for col in df.columns:
            if col not in self.schema['columns']:
                continue
            
            col_schema = self.schema['columns'][col]
            drift_info = {}
            
            # Numeric drift detection
            if pd.api.types.is_numeric_dtype(df[col]) and 'mean' in col_schema:
                col_data = df[col].dropna()
                if len(col_data) > 0:
                    # Statistical drift using z-score
                    mean_diff = abs(col_data.mean() - col_schema['mean'])
                    std = col_schema.get('std', 1)
                    z_score = mean_diff / std if std > 0 else 0
                    
                    if z_score > 2:  # Significant drift
                        drift_info['mean_drift'] = {
                            'expected': col_schema['mean'],
                            'actual': float(col_data.mean()),
                            'z_score': float(z_score)
                        }
                    
                    # Range drift
                    if col_data.min() < col_schema['min'] * 0.8 or col_data.max() > col_schema['max'] * 1.2:
                        drift_info['range_drift'] = {
                            'expected_range': [col_schema['min'], col_schema['max']],
                            'actual_range': [float(col_data.min()), float(col_data.max())]
                        }
            
            # Categorical drift detection
            if col_schema.get('unique_values'):
                expected_values = set(col_schema['unique_values'])
                actual_values = set(df[col].dropna().unique())
                new_values = actual_values - expected_values
                missing_values = expected_values - actual_values
                
                if new_values or missing_values:
                    drift_info['categorical_drift'] = {
                        'new_values': list(new_values),
                        'missing_values': list(missing_values),
                        'new_value_count': len(new_values),
                        'missing_value_count': len(missing_values)
                    }
            
            if drift_info:
                drift_report['has_drift'] = True
                drift_report['drift_columns'].append(col)
                drift_report['drift_details'][col] = drift_info
        
        return drift_report
    
    def export_schema(self) -> Dict[str, Any]:
        """
        Export schema as JSON-serializable dictionary.
        
        Returns:
            Schema dictionary
        """
        if self.schema is None:
            return {'error': 'No schema learned yet'}
        
        return {
            'schema': self.schema,
            'exported_at': datetime.now().isoformat(),
            'version': '1.0'
        }
    
    def import_schema(self, schema_dict: Dict[str, Any]) -> None:
        """
        Import schema from dictionary.
        
        Args:
            schema_dict: Schema dictionary (from export_schema)
        """
        if 'schema' in schema_dict:
            self.schema = schema_dict['schema']
            self.learned_at = datetime.fromisoformat(schema_dict['schema']['learned_at'])
        else:
            # Assume the dict itself is the schema
            self.schema = schema_dict
            self.learned_at = datetime.now()
    
    def get_schema_summary(self) -> Dict[str, Any]:
        """
        Get a human-readable summary of the schema.
        
        Returns:
            Schema summary
        """
        if self.schema is None:
            return {'error': 'No schema learned yet'}
        
        summary = {
            'learned_at': self.schema['learned_at'],
            'total_columns': len(self.schema['columns']),
            'column_types': {},
            'nullable_columns': [],
            'numeric_columns': [],
            'categorical_columns': [],
            'datetime_columns': []
        }
        
        for col, col_schema in self.schema['columns'].items():
            dtype = col_schema['dtype']
            
            if dtype not in summary['column_types']:
                summary['column_types'][dtype] = 0
            summary['column_types'][dtype] += 1
            
            if col_schema['nullable']:
                summary['nullable_columns'].append(col)
            
            if 'min' in col_schema and 'max' in col_schema:
                summary['numeric_columns'].append(col)
            elif 'unique_values' in col_schema or 'sample_values' in col_schema:
                summary['categorical_columns'].append(col)
            elif 'min_date' in col_schema:
                summary['datetime_columns'].append(col)
        
        return summary
