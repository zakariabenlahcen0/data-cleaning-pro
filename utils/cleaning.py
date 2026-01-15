import pandas as pd
import numpy as np
import re
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import KNNImputer, SimpleImputer, IterativeImputer
from sklearn.preprocessing import (
    OneHotEncoder,
    LabelEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    PowerTransformer,
    QuantileTransformer
)
from sklearn.ensemble import IsolationForest
from typing import Union, List, Tuple, Optional
import warnings
import streamlit as st
warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════════════════════
# 0. HELPER FUNCTIONS & METRICS
# ════════════════════════════════════════════════════════════════

def calculate_data_quality_metrics(df: pd.DataFrame) -> dict:
    """Calculate comprehensive data quality score"""
    if df is None or df.empty:
        return {
            "completeness": 0.0,
            "uniqueness": 0.0,
            "quality_score": 0.0,
            "missing_cells": 0,
            "duplicate_rows": 0,
            "total_rows": 0,
            "total_columns": 0,
        }
    
    total_cells = df.size
    missing_cells = df.isnull().sum().sum()
    duplicate_rows = df.duplicated().sum()
    completeness = ((total_cells - missing_cells) / total_cells) * 100 if total_cells > 0 else 0
    uniqueness = ((len(df) - duplicate_rows) / len(df)) * 100 if len(df) > 0 else 100
    overall_quality = (completeness * 0.6 + uniqueness * 0.4)
    
    return {
        "completeness": round(completeness, 1),
        "uniqueness": round(uniqueness, 1),
        "quality_score": round(overall_quality, 1),
        "missing_cells": int(missing_cells),
        "duplicate_rows": int(duplicate_rows),
        "total_rows": len(df),
        "total_columns": len(df.columns),
    }

def show_operation_feedback(df_before: pd.DataFrame, df_after: pd.DataFrame, operation_name: str):
    """Display comprehensive before/after feedback"""
    before_metrics = calculate_data_quality_metrics(df_before)
    after_metrics = calculate_data_quality_metrics(df_after)
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 BEFORE")
        st.metric("Rows", before_metrics["total_rows"])
        st.metric("Missing Values", before_metrics["missing_cells"])
        st.metric("Quality Score", f"{before_metrics['quality_score']}%")
        st.dataframe(df_before.head(3), use_container_width=True)
    
    with col2:
        st.subheader("✨ AFTER")
        st.metric("Rows", after_metrics["total_rows"])
        st.metric("Missing Values", after_metrics["missing_cells"])
        st.metric("Quality Score", f"{after_metrics['quality_score']}%")
        st.dataframe(df_after.head(3), use_container_width=True)
    
    st.divider()
    st.subheader("📈 Improvements")
    improvements = []
    
    if after_metrics['total_rows'] < before_metrics['total_rows']:
        rows_removed = before_metrics['total_rows'] - after_metrics['total_rows']
        improvement_pct = (rows_removed / before_metrics['total_rows']) * 100
        improvements.append(f"✅ Removed {rows_removed} rows ({improvement_pct:.1f}%)")
    
    if after_metrics['missing_cells'] < before_metrics['missing_cells']:
        improvements.append(f"✅ Fixed {before_metrics['missing_cells'] - after_metrics['missing_cells']} missing values")
    
    if after_metrics['duplicate_rows'] < before_metrics['duplicate_rows']:
        improvements.append(f"✅ Removed {before_metrics['duplicate_rows'] - after_metrics['duplicate_rows']} duplicates")
    
    if after_metrics['quality_score'] > before_metrics['quality_score']:
        improvement = after_metrics['quality_score'] - before_metrics['quality_score']
        improvements.append(f"✅ Quality improved by {improvement:.1f} points")
    
    if not improvements:
        st.info("ℹ️ No structural changes (rows/missing/dupes) detected, but values transformed.")
    else:
        for improvement in improvements:
            st.success(improvement)

def validate_dataframe(df: pd.DataFrame):
    """Ensure input is a valid DataFrame."""
    if df is None:
        raise ValueError("Input is None.")
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df)}")
    if df.empty:
        raise ValueError("DataFrame is empty.")

# ════════════════════════════════════════════════════════════════
# 1. VALEURS MANQUANTES (MISSING VALUES)
# ════════════════════════════════════════════════════════════════

def remove_missing_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows containing any missing values."""
    validate_dataframe(df)
    try:
        return df.dropna()
    except Exception as e:
        raise RuntimeError(f"Error removing missing rows: {str(e)}")

def fill_missing_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values in numeric columns with the mean."""
    validate_dataframe(df)
    try:
        df_filled = df.copy()
        numeric_cols = df_filled.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            df_filled[numeric_cols] = df_filled[numeric_cols].fillna(df_filled[numeric_cols].mean())
        return df_filled
    except Exception as e:
        raise RuntimeError(f"Error filling with mean: {str(e)}")

def fill_missing_median(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values in numeric columns with the median."""
    validate_dataframe(df)
    try:
        df_filled = df.copy()
        numeric_cols = df_filled.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            df_filled[numeric_cols] = df_filled[numeric_cols].fillna(df_filled[numeric_cols].median())
        return df_filled
    except Exception as e:
        raise RuntimeError(f"Error filling with median: {str(e)}")

def fill_missing_mode(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values in all columns with the mode (most frequent value)."""
    validate_dataframe(df)
    try:
        df_filled = df.copy()
        for col in df_filled.columns:
            if df_filled[col].isnull().any():
                mode_series = df_filled[col].mode()
                if not mode_series.empty:
                    df_filled[col] = df_filled[col].fillna(mode_series[0])
        return df_filled
    except Exception as e:
        raise RuntimeError(f"Error filling with mode: {str(e)}")

def fill_missing_knn(df: pd.DataFrame, n_neighbors: int = 5) -> pd.DataFrame:
    """Fill missing values using K-Nearest Neighbors. Only applies to numeric columns."""
    validate_dataframe(df)
    try:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return df
        df_filled = df.copy()
        imputer = KNNImputer(n_neighbors=n_neighbors)
        matrix = imputer.fit_transform(df_filled[numeric_cols])
        df_filled[numeric_cols] = pd.DataFrame(matrix, columns=numeric_cols, index=df.index)
        return df_filled
    except Exception as e:
        raise RuntimeError(f"KNN Imputation failed: {str(e)}")

def fill_missing_simple_imputer(df: pd.DataFrame, strategy: str = 'mean') -> pd.DataFrame:
    """Uses sklearn SimpleImputer."""
    validate_dataframe(df)
    try:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return df
        df_filled = df.copy()
        imputer = SimpleImputer(strategy=strategy)
        matrix = imputer.fit_transform(df_filled[numeric_cols])
        df_filled[numeric_cols] = pd.DataFrame(matrix, columns=numeric_cols, index=df.index)
        return df_filled
    except Exception as e:
        raise RuntimeError(f"Simple Imputer failed: {str(e)}")

def fill_missing_iterative(df: pd.DataFrame, max_iter: int = 10) -> pd.DataFrame:
    """Uses sklearn IterativeImputer (MICE)."""
    validate_dataframe(df)
    try:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return df
        df_filled = df.copy()
        imputer = IterativeImputer(max_iter=max_iter, random_state=42)
        matrix = imputer.fit_transform(df_filled[numeric_cols])
        df_filled[numeric_cols] = pd.DataFrame(matrix, columns=numeric_cols, index=df.index)
        return df_filled
    except Exception as e:
        raise RuntimeError(f"Iterative Imputation failed: {str(e)}")

def fill_missing_forward_fill(df: pd.DataFrame) -> pd.DataFrame:
    """Forward fill followed by backward fill."""
    validate_dataframe(df)
    try:
        return df.ffill().bfill()
    except Exception as e:
        raise RuntimeError(f"Forward fill failed: {str(e)}")

def fill_missing_interpolate(df: pd.DataFrame) -> pd.DataFrame:
    """Linear interpolation for missing values."""
    validate_dataframe(df)
    try:
        return df.interpolate(method='linear', limit_direction='both')
    except Exception as e:
        raise RuntimeError(f"Interpolation failed: {str(e)}")

# ════════════════════════════════════════════════════════════════
# 1b. COLUMN-SPECIFIC MISSING VALUE FUNCTIONS
# ════════════════════════════════════════════════════════════════

def fill_missing_mean_column(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Fill missing values in specified numeric columns with the mean."""
    validate_dataframe(df)
    try:
        df_filled = df.copy()
        for col in columns:
            if col in df_filled.columns and pd.api.types.is_numeric_dtype(df_filled[col]):
                df_filled[col] = df_filled[col].fillna(df_filled[col].mean())
        return df_filled
    except Exception as e:
        raise RuntimeError(f"Error filling with mean: {str(e)}")

def fill_missing_median_column(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Fill missing values in specified numeric columns with the median."""
    validate_dataframe(df)
    try:
        df_filled = df.copy()
        for col in columns:
            if col in df_filled.columns and pd.api.types.is_numeric_dtype(df_filled[col]):
                df_filled[col] = df_filled[col].fillna(df_filled[col].median())
        return df_filled
    except Exception as e:
        raise RuntimeError(f"Error filling with median: {str(e)}")

def fill_missing_mode_column(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Fill missing values in specified columns with the mode."""
    validate_dataframe(df)
    try:
        df_filled = df.copy()
        for col in columns:
            if col in df_filled.columns and df_filled[col].isnull().any():
                mode_series = df_filled[col].mode()
                if not mode_series.empty:
                    df_filled[col] = df_filled[col].fillna(mode_series[0])
        return df_filled
    except Exception as e:
        raise RuntimeError(f"Error filling with mode: {str(e)}")

def fill_missing_forward_fill_column(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Forward fill followed by backward fill for specified columns."""
    validate_dataframe(df)
    try:
        df_filled = df.copy()
        for col in columns:
            if col in df_filled.columns:
                df_filled[col] = df_filled[col].ffill().bfill()
        return df_filled
    except Exception as e:
        raise RuntimeError(f"Forward fill failed: {str(e)}")

def remove_missing_rows_column(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Remove rows containing missing values in specified columns."""
    validate_dataframe(df)
    try:
        return df.dropna(subset=columns)
    except Exception as e:
        raise RuntimeError(f"Error removing missing rows: {str(e)}")

# ════════════════════════════════════════════════════════════════
# 2. VALEURS ABERRANTES (OUTLIERS)
# ════════════════════════════════════════════════════════════════

def detect_outliers_iqr(df: pd.DataFrame, column: Optional[str] = None) -> pd.Series:
    """Detect outliers using IQR method."""
    validate_dataframe(df)
    try:
        if column is None:
            return pd.Series([False]*len(df), index=df.index)
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        return (df[column] < lower) | (df[column] > upper)
    except Exception:
        return pd.Series([False]*len(df), index=df.index)

def detect_outliers_zscore(df: pd.DataFrame, column: Optional[str] = None, threshold: float = 3.0) -> pd.Series:
    """Detect outliers using Z-Score."""
    validate_dataframe(df)
    try:
        if column is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            mask = pd.Series([False]*len(df), index=df.index)
            from scipy import stats
            for col in numeric_cols:
                z = np.abs(stats.zscore(df[col].dropna()))
                z_series = pd.Series(z, index=df[col].dropna().index)
                mask = mask | (z_series > threshold).reindex(df.index, fill_value=False)
            return mask
        from scipy import stats
        z = np.abs(stats.zscore(df[column].dropna()))
        return (pd.Series(z, index=df[column].dropna().index) > threshold).reindex(df.index, fill_value=False)
    except Exception:
        return pd.Series([False]*len(df), index=df.index)

def detect_outliers_isolation_forest(df: pd.DataFrame, contamination: float = 0.1) -> pd.Series:
    """Detect outliers using Isolation Forest."""
    validate_dataframe(df)
    try:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return pd.Series([False]*len(df), index=df.index)
        X = df[numeric_cols].fillna(df[numeric_cols].mean())
        iso = IsolationForest(contamination=contamination, random_state=42)
        preds = iso.fit_predict(X)
        return pd.Series(preds == -1, index=df.index)
    except Exception:
        return pd.Series([False]*len(df), index=df.index)

def remove_outliers_iqr(df: pd.DataFrame, columns: Optional[List[str]] = None, multiplier: float = 1.5) -> pd.DataFrame:
    """Remove outliers using Interquartile Range Rule."""
    validate_dataframe(df)
    try:
        df_clean = df.copy()
        cols = columns if columns else df.select_dtypes(include=[np.number]).columns
        for col in cols:
            if col not in df.columns:
                continue
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - multiplier * IQR
            upper = Q3 + multiplier * IQR
            df_clean = df_clean[(df_clean[col] >= lower) & (df_clean[col] <= upper)]
        return df_clean
    except Exception as e:
        raise RuntimeError(f"IQR Removal failed: {str(e)}")

def remove_outliers_zscore(df: pd.DataFrame, columns: Optional[List[str]] = None, threshold: float = 3.0) -> pd.DataFrame:
    """Remove outliers using Z-Score."""
    validate_dataframe(df)
    try:
        from scipy import stats
        df_clean = df.copy()
        cols = columns if columns else df.select_dtypes(include=[np.number]).columns
        valid_cols = [c for c in cols if df[c].std() > 0]
        if not valid_cols:
            return df_clean
        for col in valid_cols:
            z = np.abs((df[col] - df[col].mean()) / df[col].std())
            df_clean = df_clean[z < threshold]
        return df_clean
    except Exception as e:
        raise RuntimeError(f"Z-Score Removal failed: {str(e)}")

def remove_outliers_isolation_forest(df: pd.DataFrame, contamination: float = 0.1) -> pd.DataFrame:
    """Remove outliers using Isolation Forest (Machine Learning)."""
    validate_dataframe(df)
    try:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return df
        X = df[numeric_cols].fillna(df[numeric_cols].mean())
        iso = IsolationForest(contamination=contamination, random_state=42)
        preds = iso.fit_predict(X)
        return df[preds != -1]
    except Exception as e:
        raise RuntimeError(f"Isolation Forest failed: {str(e)}")

def winsorize_outliers(df: pd.DataFrame, columns: Optional[List[str]] = None, limits: Tuple[float, float] = (0.05, 0.05)) -> pd.DataFrame:
    """Cap outliers at specific percentiles."""
    validate_dataframe(df)
    try:
        df_clean = df.copy()
        cols = columns if columns else df.select_dtypes(include=[np.number]).columns
        for col in cols:
            if col in df_clean.columns:
                lower = df_clean[col].quantile(limits[0])
                upper = df_clean[col].quantile(1 - limits[1])
                df_clean[col] = df_clean[col].clip(lower=lower, upper=upper)
        return df_clean
    except Exception as e:
        raise RuntimeError(f"Winsorization failed: {str(e)}")

# ════════════════════════════════════════════════════════════════
# 3. ENCODAGE (ENCODING)
# ════════════════════════════════════════════════════════════════

def onehot_encode(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Apply One-Hot Encoding to selected columns."""
    validate_dataframe(df)
    try:
        if not columns:
            return df
        return pd.get_dummies(df, columns=columns, prefix=columns)
    except Exception as e:
        raise RuntimeError(f"One-Hot Encoding failed: {str(e)}")

def label_encode(df: pd.DataFrame, columns: List[str]) -> Tuple[pd.DataFrame, dict]:
    """Apply Label Encoding. Returns new DF and encoder mapping."""
    validate_dataframe(df)
    try:
        df_encoded = df.copy()
        encoders = {}
        if not columns:
            return df_encoded, encoders
        for col in columns:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            encoders[col] = le
        return df_encoded, encoders
    except Exception as e:
        raise RuntimeError(f"Label Encoding failed: {str(e)}")

def ordinal_encode(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Apply Ordinal Encoding."""
    validate_dataframe(df)
    try:
        if not columns:
            return df
        df_encoded = df.copy()
        oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        df_encoded[columns] = oe.fit_transform(df_encoded[columns].astype(str))
        return df_encoded
    except Exception as e:
        raise RuntimeError(f"Ordinal Encoding failed: {str(e)}")

# ════════════════════════════════════════════════════════════════
# 4. DUPLICATES
# ════════════════════════════════════════════════════════════════

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows."""
    validate_dataframe(df)
    try:
        return df.drop_duplicates()
    except Exception as e:
        raise RuntimeError(f"Duplicate removal failed: {str(e)}")

def detect_duplicates(df: pd.DataFrame) -> pd.Series:
    """Return boolean series for duplicates."""
    validate_dataframe(df)
    return df.duplicated()

# ════════════════════════════════════════════════════════════════
# 5. SCALING
# ════════════════════════════════════════════════════════════════

def standardize_scaler(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Apply StandardScaler (Z-score normalization)."""
    validate_dataframe(df)
    try:
        if not columns:
            return df
        df_scaled = df.copy()
        scaler = StandardScaler()
        df_scaled[columns] = scaler.fit_transform(df_scaled[columns])
        return df_scaled
    except Exception as e:
        raise RuntimeError(f"StandardScaler failed: {str(e)}")

def minmax_scaler(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Apply MinMaxScaler (0-1)."""
    validate_dataframe(df)
    try:
        if not columns:
            return df
        df_scaled = df.copy()
        scaler = MinMaxScaler()
        df_scaled[columns] = scaler.fit_transform(df_scaled[columns])
        return df_scaled
    except Exception as e:
        raise RuntimeError(f"MinMaxScaler failed: {str(e)}")

def robust_scaler(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Apply RobustScaler (outlier robust)."""
    validate_dataframe(df)
    try:
        if not columns:
            return df
        df_scaled = df.copy()
        scaler = RobustScaler()
        df_scaled[columns] = scaler.fit_transform(df_scaled[columns])
        return df_scaled
    except Exception as e:
        raise RuntimeError(f"RobustScaler failed: {str(e)}")

# ════════════════════════════════════════════════════════════════
# 6. TRANSFORMATIONS
# ════════════════════════════════════════════════════════════════

def power_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Power Transformer (Yeo-Johnson)."""
    validate_dataframe(df)
    try:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return df
        df_trans = df.copy()
        if df_trans[numeric_cols].isnull().any().any():
            df_trans[numeric_cols] = df_trans[numeric_cols].fillna(df_trans[numeric_cols].mean())
        pt = PowerTransformer()
        df_trans[numeric_cols] = pt.fit_transform(df_trans[numeric_cols])
        return df_trans
    except Exception as e:
        raise RuntimeError(f"Power Transform failed: {str(e)}")

def quantile_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Quantile Transformer."""
    validate_dataframe(df)
    try:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return df
        df_trans = df.copy()
        if df_trans[numeric_cols].isnull().any().any():
            df_trans[numeric_cols] = df_trans[numeric_cols].fillna(df_trans[numeric_cols].mean())
        qt = QuantileTransformer(output_distribution='normal', random_state=42)
        df_trans[numeric_cols] = qt.fit_transform(df_trans[numeric_cols])
        return df_trans
    except Exception as e:
        raise RuntimeError(f"Quantile Transform failed: {str(e)}")

def log_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Log1p Transform (safe for zeros)."""
    validate_dataframe(df)
    try:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df_trans = df.copy()
        for col in numeric_cols:
            if (df_trans[col] > -1).all():
                df_trans[col] = np.log1p(df_trans[col])
        return df_trans
    except Exception as e:
        raise RuntimeError(f"Log Transform failed: {str(e)}")

def sqrt_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Sqrt Transform."""
    validate_dataframe(df)
    try:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df_trans = df.copy()
        for col in numeric_cols:
            if (df_trans[col] >= 0).all():
                df_trans[col] = np.sqrt(df_trans[col])
        return df_trans
    except Exception as e:
        raise RuntimeError(f"Sqrt Transform failed: {str(e)}")

# ════════════════════════════════════════════════════════════════
# 6b. COLUMN-SPECIFIC TRANSFORMATIONS
# ════════════════════════════════════════════════════════════════

def power_transform_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Apply Power Transformer (Yeo-Johnson) to specific columns."""
    validate_dataframe(df)
    try:
        if not columns:
            return df
        df_trans = df.copy()
        # Filter to only numeric columns that exist
        valid_cols = [col for col in columns if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]
        if not valid_cols:
            return df
        # Fill missing values in selected columns
        if df_trans[valid_cols].isnull().any().any():
            df_trans[valid_cols] = df_trans[valid_cols].fillna(df_trans[valid_cols].mean())
        pt = PowerTransformer()
        df_trans[valid_cols] = pt.fit_transform(df_trans[valid_cols])
        return df_trans
    except Exception as e:
        raise RuntimeError(f"Power Transform failed: {str(e)}")

def quantile_transform_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Apply Quantile Transformer to specific columns."""
    validate_dataframe(df)
    try:
        if not columns:
            return df
        df_trans = df.copy()
        # Filter to only numeric columns that exist
        valid_cols = [col for col in columns if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]
        if not valid_cols:
            return df
        # Fill missing values in selected columns
        if df_trans[valid_cols].isnull().any().any():
            df_trans[valid_cols] = df_trans[valid_cols].fillna(df_trans[valid_cols].mean())
        qt = QuantileTransformer(output_distribution='normal', random_state=42)
        df_trans[valid_cols] = qt.fit_transform(df_trans[valid_cols])
        return df_trans
    except Exception as e:
        raise RuntimeError(f"Quantile Transform failed: {str(e)}")

def log_transform_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Apply Log1p Transform (safe for zeros) to specific columns."""
    validate_dataframe(df)
    try:
        if not columns:
            return df
        df_trans = df.copy()
        for col in columns:
            if col in df_trans.columns and pd.api.types.is_numeric_dtype(df_trans[col]):
                if (df_trans[col] > -1).all():
                    df_trans[col] = np.log1p(df_trans[col])
        return df_trans
    except Exception as e:
        raise RuntimeError(f"Log Transform failed: {str(e)}")

def sqrt_transform_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Apply Sqrt Transform to specific columns."""
    validate_dataframe(df)
    try:
        if not columns:
            return df
        df_trans = df.copy()
        for col in columns:
            if col in df_trans.columns and pd.api.types.is_numeric_dtype(df_trans[col]):
                if (df_trans[col] >= 0).all():
                    df_trans[col] = np.sqrt(df_trans[col])
        return df_trans
    except Exception as e:
        raise RuntimeError(f"Sqrt Transform failed: {str(e)}")


# ════════════════════════════════════════════════════════════════
# 7. DISCRETIZATION
# ════════════════════════════════════════════════════════════════

def discretize_equal_width(df: pd.DataFrame, column: str, n_bins: int = 5) -> pd.DataFrame:
    """Discretize using equal width bins."""
    validate_dataframe(df)
    try:
        df_disc = df.copy()
        df_disc[column] = pd.cut(df_disc[column], bins=n_bins)
        return df_disc
    except Exception as e:
        raise RuntimeError(f"Equal Width Discretization failed: {str(e)}")

def discretize_equal_frequency(df: pd.DataFrame, column: str, n_bins: int = 5) -> pd.DataFrame:
    """Discretize using equal frequency bins."""
    validate_dataframe(df)
    try:
        df_disc = df.copy()
        df_disc[column] = pd.qcut(df_disc[column], q=n_bins, duplicates='drop')
        return df_disc
    except Exception as e:
        raise RuntimeError(f"Equal Frequency Discretization failed: {str(e)}")

def binarize(df: pd.DataFrame, column: str, threshold: float) -> pd.DataFrame:
    """Binarize column at threshold."""
    validate_dataframe(df)
    try:
        df_bin = df.copy()
        df_bin[column] = (df_bin[column] >= threshold).astype(int)
        return df_bin
    except Exception as e:
        raise RuntimeError(f"Binarization failed: {str(e)}")

# ════════════════════════════════════════════════════════════════
# 8. DATES & TIME FEATURES
# ════════════════════════════════════════════════════════════════

def parse_datetime(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Parse columns as datetime."""
    validate_dataframe(df)
    try:
        df_parsed = df.copy()
        for col in columns:
            df_parsed[col] = pd.to_datetime(df_parsed[col], errors='coerce')
        return df_parsed
    except Exception as e:
        raise RuntimeError(f"Datetime Parsing failed: {str(e)}")

def extract_datetime_features(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Extract datetime components (year, month, day, day of week)."""
    validate_dataframe(df)
    try:
        df_new = df.copy()
        if not pd.api.types.is_datetime64_any_dtype(df_new[col]):
            raise ValueError(f"Column '{col}' is not datetime.")
        dt = df_new[col].dt
        df_new[f'{col}_year'] = dt.year
        df_new[f'{col}_month'] = dt.month
        df_new[f'{col}_day'] = dt.day
        df_new[f'{col}_dow'] = dt.dayofweek
        return df_new
    except Exception as e:
        raise RuntimeError(f"Feature Extraction failed: {str(e)}")

def clean_text(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Clean text column (lowercase, strip, remove special chars)."""
    validate_dataframe(df)
    try:
        df_clean = df.copy()
        s = df_clean[column].astype(str)
        s = s.str.lower().str.strip().str.replace(r'[^\w\s]', '', regex=True)
        df_clean[column] = s
        return df_clean
    except Exception as e:
        raise RuntimeError(f"Text Cleaning failed: {str(e)}")

def clean_text_custom(df: pd.DataFrame, column: str, lowercase: bool = True, 
                      strip: bool = True, remove_punctuation: bool = False,
                      remove_special_chars: bool = False,
                      remove_extra_spaces: bool = True) -> pd.DataFrame:
    """Clean text column with granular control over operations.
    
    Args:
        lowercase: Convert to lowercase
        strip: Remove leading/trailing whitespace
        remove_punctuation: Remove punctuation only (.,!?;:'"-)
        remove_special_chars: Remove all non-alphanumeric characters except spaces
        remove_extra_spaces: Replace multiple spaces with single space
    """
    validate_dataframe(df)
    try:
        df_clean = df.copy()
        s = df_clean[column].astype(str)
        
        if strip:
            s = s.str.strip()
        
        if lowercase:
            s = s.str.lower()
        
        if remove_punctuation:
            # Remove common punctuation marks only
            s = s.str.replace(r'[.,!?;:\'"()\[\]{}\-]', '', regex=True)
        
        if remove_special_chars:
            # Remove all non-alphanumeric characters except spaces
            s = s.str.replace(r'[^\w\s]', '', regex=True)
        
        if remove_extra_spaces:
            s = s.str.replace(r'\s+', ' ', regex=True)
        
        df_clean[column] = s
        return df_clean
    except Exception as e:
        raise RuntimeError(f"Custom Text Cleaning failed: {str(e)}")

def clean_numeric_text(df: pd.DataFrame, column: str, 
                       remove_currency: bool = True,
                       remove_units: bool = True,
                       remove_thousands_sep: bool = True,
                       custom_pattern: str = None) -> pd.DataFrame:
    """Clean text from columns containing numeric values with text.
    
    This function is designed for columns like "70 years", "$1,500.50", "25kg"
    where you want to extract the numeric part while preserving decimal points.
    
    Args:
        column: Column to clean
        remove_currency: Remove currency symbols ($, €, £, etc.)
        remove_units: Remove common units (years, kg, m, cm, etc.)
        remove_thousands_sep: Remove thousands separators (,)
        custom_pattern: Custom regex pattern to remove (advanced)
    
    Returns:
        DataFrame with cleaned column (still as string, ready for numeric conversion)
    """
    validate_dataframe(df)
    try:
        df_clean = df.copy()
        s = df_clean[column].astype(str)
        
        # Remove currency symbols
        if remove_currency:
            s = s.str.replace(r'[$€£¥₹]', '', regex=True)
        
        # Remove common units (preserving numbers and decimal points)
        if remove_units:
            # Common units: years, year, kg, g, m, cm, mm, km, etc.
            s = s.str.replace(r'\s*(years?|months?|days?|hours?|minutes?|seconds?)\s*', '', regex=True, flags=re.IGNORECASE)
            s = s.str.replace(r'\s*(kg|g|mg|lb|oz|m|cm|mm|km|ft|in)\s*', '', regex=True, flags=re.IGNORECASE)
        
        # Remove thousands separators
        if remove_thousands_sep:
            s = s.str.replace(',', '', regex=False)
        
        # Apply custom pattern if provided
        if custom_pattern:
            s = s.str.replace(custom_pattern, '', regex=True)
        
        # Clean up extra spaces
        s = s.str.strip()
        s = s.str.replace(r'\s+', ' ', regex=True)
        
        df_clean[column] = s
        return df_clean
    except Exception as e:
        raise RuntimeError(f"Numeric Text Cleaning failed: {str(e)}")


def drop_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Drop specified columns from DataFrame."""
    validate_dataframe(df)
    try:
        if not columns:
            raise ValueError("No columns specified for deletion")
        
        # Validate all columns exist
        missing_cols = [col for col in columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Columns not found: {', '.join(missing_cols)}")
        
        return df.drop(columns=columns)
    except Exception as e:
        raise RuntimeError(f"Drop columns failed: {str(e)}")

def random_sampling(df: pd.DataFrame, frac: float = 0.5) -> pd.DataFrame:
    """Random sample of DataFrame."""
    validate_dataframe(df)
    try:
        return df.sample(frac=frac)
    except Exception as e:
        raise RuntimeError(f"Sampling failed: {str(e)}")

# ════════════════════════════════════════════════════════════════
# 9. FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════════

def create_polynomial_features(df: pd.DataFrame, degree: int = 2) -> pd.DataFrame:
    """Create polynomial features."""
    validate_dataframe(df)
    try:
        from sklearn.preprocessing import PolynomialFeatures
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return df
        df_poly = df.copy()
        pf = PolynomialFeatures(degree=degree, include_bias=False)
        poly_feats = pf.fit_transform(df_poly[numeric_cols].fillna(0))
        feat_names = pf.get_feature_names_out(numeric_cols)
        poly_df = pd.DataFrame(poly_feats, columns=feat_names, index=df.index)
        return pd.concat([df_poly.drop(columns=numeric_cols), poly_df], axis=1)
    except Exception as e:
        raise RuntimeError(f'Polynomial Features failed: {str(e)}')

def create_interaction_features(df: pd.DataFrame, col1: str, col2: str) -> pd.DataFrame:
    """Create interaction feature between two columns."""
    validate_dataframe(df)
    try:
        df_new = df.copy()
        df_new[f'{col1}_x_{col2}'] = df_new[col1] * df_new[col2]
        return df_new
    except Exception as e:
        raise RuntimeError(f'Interaction failed: {str(e)}')