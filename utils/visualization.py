"""
Visualization Module for Data Cleaning Pro
Provides enhanced visualizations for outlier detection and data analysis.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, Any, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


def visualize_outliers(df: pd.DataFrame, column: str, method: str = 'iqr') -> Dict[str, Any]:
    """
    Create comprehensive visualization of detected outliers.
    
    Args:
        df: Input DataFrame
        column: Column name to analyze
        method: Detection method ('iqr', 'zscore', or 'isolation_forest')
        
    Returns:
        Dictionary with figures and statistics
    """
    if column not in df.columns:
        return {'error': f"Column '{column}' not found"}
    
    if not pd.api.types.is_numeric_dtype(df[column]):
        return {'error': f"Column '{column}' is not numeric"}
    
    col_data = df[column].dropna()
    
    if len(col_data) == 0:
        return {'error': f"Column '{column}' has no non-null values"}
    
    # Detect outliers based on method
    if method == 'iqr':
        outliers_mask, stats = _detect_outliers_iqr(col_data)
        method_name = "IQR (Interquartile Range)"
    elif method == 'zscore':
        outliers_mask, stats = _detect_outliers_zscore(col_data)
        method_name = "Z-Score"
    else:
        outliers_mask, stats = _detect_outliers_iqr(col_data)  # Default to IQR
        method_name = "IQR (Interquartile Range)"
    
    outlier_count = outliers_mask.sum()
    outlier_pct = (outlier_count / len(col_data)) * 100
    
    # Create visualizations
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Box Plot with Outliers', 'Histogram with Outliers Highlighted'),
        specs=[[{'type': 'box'}, {'type': 'histogram'}]]
    )
    
    # Box plot
    fig.add_trace(
        go.Box(
            y=col_data,
            name=column,
            boxmean='sd',
            marker_color='lightblue',
            marker=dict(
                outliercolor='red',
                line=dict(outliercolor='red', outlierwidth=2)
            )
        ),
        row=1, col=1
    )
    
    # Histogram with outliers highlighted
    outlier_values = col_data[outliers_mask]
    normal_values = col_data[~outliers_mask]
    
    fig.add_trace(
        go.Histogram(
            x=normal_values,
            name='Normal',
            marker_color='lightblue',
            opacity=0.7,
            nbinsx=30
        ),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Histogram(
            x=outlier_values,
            name='Outliers',
            marker_color='red',
            opacity=0.7,
            nbinsx=30
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        title_text=f"Outlier Analysis: {column} ({method_name})",
        showlegend=True,
        height=400
    )
    
    # Generate recommendation
    if outlier_pct < 1:
        recommendation = "Low outlier percentage - safe to remove if desired"
        severity = "low"
    elif outlier_pct < 5:
        recommendation = "Moderate outliers - review before removal"
        severity = "medium"
    elif outlier_pct < 10:
        recommendation = "High outlier percentage - investigate data quality"
        severity = "high"
    else:
        recommendation = "Very high outlier percentage - may indicate data issues or need different detection method"
        severity = "critical"
    
    return {
        'figure': fig,
        'statistics': {
            'total_values': len(col_data),
            'outlier_count': int(outlier_count),
            'outlier_percentage': round(outlier_pct, 2),
            'normal_count': int(len(col_data) - outlier_count),
            **stats
        },
        'recommendation': recommendation,
        'severity': severity,
        'method': method_name
    }


def _detect_outliers_iqr(data: pd.Series) -> Tuple[pd.Series, Dict[str, float]]:
    """Detect outliers using IQR method."""
    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers_mask = (data < lower_bound) | (data > upper_bound)
    
    stats = {
        'Q1': float(Q1),
        'Q3': float(Q3),
        'IQR': float(IQR),
        'lower_bound': float(lower_bound),
        'upper_bound': float(upper_bound)
    }
    
    return outliers_mask, stats


def _detect_outliers_zscore(data: pd.Series, threshold: float = 3.0) -> Tuple[pd.Series, Dict[str, float]]:
    """Detect outliers using Z-score method."""
    mean = data.mean()
    std = data.std()
    z_scores = np.abs((data - mean) / std)
    
    outliers_mask = z_scores > threshold
    
    stats = {
        'mean': float(mean),
        'std': float(std),
        'threshold': threshold,
        'max_z_score': float(z_scores.max())
    }
    
    return outliers_mask, stats


def create_distribution_plot(df: pd.DataFrame, column: str) -> go.Figure:
    """
    Create distribution plot with normal curve overlay.
    
    Args:
        df: Input DataFrame
        column: Column name to plot
        
    Returns:
        Plotly figure
    """
    if column not in df.columns or not pd.api.types.is_numeric_dtype(df[column]):
        return None
    
    col_data = df[column].dropna()
    
    # Create histogram
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=col_data,
        name='Actual Distribution',
        marker_color='lightblue',
        opacity=0.7,
        nbinsx=30
    ))
    
    # Add normal distribution overlay
    mean = col_data.mean()
    std = col_data.std()
    x_range = np.linspace(col_data.min(), col_data.max(), 100)
    normal_dist = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_range - mean) / std) ** 2)
    
    # Scale to match histogram
    normal_dist = normal_dist * len(col_data) * (col_data.max() - col_data.min()) / 30
    
    fig.add_trace(go.Scatter(
        x=x_range,
        y=normal_dist,
        name='Normal Distribution',
        line=dict(color='red', width=2)
    ))
    
    fig.update_layout(
        title=f"Distribution: {column}",
        xaxis_title=column,
        yaxis_title="Frequency",
        showlegend=True
    )
    
    return fig


def create_correlation_heatmap(df: pd.DataFrame, threshold: Optional[float] = None) -> go.Figure:
    """
    Create interactive correlation heatmap.
    
    Args:
        df: Input DataFrame
        threshold: Optional threshold to highlight strong correlations
        
    Returns:
        Plotly figure
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols) < 2:
        return None
    
    corr_matrix = df[numeric_cols].corr()
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu_r',
        zmid=0,
        text=corr_matrix.values.round(2),
        texttemplate='%{text}',
        textfont={"size": 10},
        colorbar=dict(title="Correlation")
    ))
    
    fig.update_layout(
        title="Correlation Heatmap",
        xaxis_title="Features",
        yaxis_title="Features",
        height=600
    )
    
    return fig
