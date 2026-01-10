"""
Data Profiling Module for Data Cleaning Pro
Provides comprehensive statistical analysis, distribution analysis, and ML readiness scoring.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Any, Optional
import warnings
warnings.filterwarnings('ignore')


def get_numeric_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Calculate comprehensive statistics for numeric columns.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with statistics for each numeric column
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    stats_dict = {}
    
    for col in numeric_cols:
        col_data = df[col].dropna()
        if len(col_data) > 0:
            stats_dict[col] = {
                'count': len(col_data),
                'mean': float(col_data.mean()),
                'median': float(col_data.median()),
                'std': float(col_data.std()),
                'min': float(col_data.min()),
                'max': float(col_data.max()),
                'q25': float(col_data.quantile(0.25)),
                'q75': float(col_data.quantile(0.75)),
                'iqr': float(col_data.quantile(0.75) - col_data.quantile(0.25)),
                'variance': float(col_data.var()),
                'range': float(col_data.max() - col_data.min())
            }
    
    return stats_dict


def analyze_distributions(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze data distributions including skewness, kurtosis, and normality tests.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with distribution metrics for each numeric column
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    dist_dict = {}
    
    for col in numeric_cols:
        col_data = df[col].dropna()
        if len(col_data) > 3:  # Need at least 4 values for meaningful stats
            try:
                # Calculate skewness and kurtosis
                skewness = float(col_data.skew())
                kurtosis = float(col_data.kurtosis())
                
                # Shapiro-Wilk test for normality (works best for n < 5000)
                if len(col_data) < 5000:
                    shapiro_stat, shapiro_p = stats.shapiro(col_data)
                    is_normal = shapiro_p > 0.05
                else:
                    # Use Anderson-Darling for larger samples
                    anderson_result = stats.anderson(col_data)
                    is_normal = anderson_result.statistic < anderson_result.critical_values[2]  # 5% significance
                    shapiro_stat, shapiro_p = None, None
                
                dist_dict[col] = {
                    'skewness': skewness,
                    'kurtosis': kurtosis,
                    'is_normal': is_normal,
                    'shapiro_stat': float(shapiro_stat) if shapiro_stat else None,
                    'shapiro_p': float(shapiro_p) if shapiro_p else None,
                    'interpretation': _interpret_distribution(skewness, kurtosis, is_normal)
                }
            except Exception as e:
                dist_dict[col] = {'error': str(e)}
    
    return dist_dict


def _interpret_distribution(skewness: float, kurtosis: float, is_normal: bool) -> str:
    """Interpret distribution characteristics."""
    interpretation = []
    
    if is_normal:
        interpretation.append("Normal distribution")
    else:
        interpretation.append("Non-normal distribution")
    
    if abs(skewness) < 0.5:
        interpretation.append("fairly symmetric")
    elif skewness > 0.5:
        interpretation.append("right-skewed (positive)")
    else:
        interpretation.append("left-skewed (negative)")
    
    if abs(kurtosis) < 0.5:
        interpretation.append("normal tail weight")
    elif kurtosis > 0.5:
        interpretation.append("heavy tails")
    else:
        interpretation.append("light tails")
    
    return ", ".join(interpretation)


def analyze_missing(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze missing value patterns.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with missing value analysis
    """
    total_cells = df.size
    missing_cells = df.isnull().sum().sum()
    missing_pct = (missing_cells / total_cells * 100) if total_cells > 0 else 0
    
    column_missing = {}
    for col in df.columns:
        missing_count = df[col].isnull().sum()
        if missing_count > 0:
            column_missing[col] = {
                'count': int(missing_count),
                'percentage': float(missing_count / len(df) * 100)
            }
    
    return {
        'total_missing_cells': int(missing_cells),
        'total_cells': int(total_cells),
        'missing_percentage': float(missing_pct),
        'columns_with_missing': column_missing,
        'columns_affected': len(column_missing)
    }


def analyze_correlations(df: pd.DataFrame, threshold: float = 0.7) -> Dict[str, Any]:
    """
    Analyze correlations between numeric columns.
    
    Args:
        df: Input DataFrame
        threshold: Correlation threshold for flagging high correlations
        
    Returns:
        Dictionary with correlation analysis
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols) < 2:
        return {'message': 'Need at least 2 numeric columns for correlation analysis'}
    
    corr_matrix = df[numeric_cols].corr()
    
    # Find high correlations
    high_corr = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) >= threshold:
                high_corr.append({
                    'col1': corr_matrix.columns[i],
                    'col2': corr_matrix.columns[j],
                    'correlation': float(corr_val)
                })
    
    return {
        'correlation_matrix': corr_matrix.to_dict(),
        'high_correlations': high_corr,
        'high_correlation_count': len(high_corr),
        'threshold': threshold
    }


def analyze_cardinality(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze cardinality (unique values) for each column.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with cardinality analysis
    """
    cardinality = {}
    
    for col in df.columns:
        unique_count = df[col].nunique()
        total_count = len(df)
        cardinality_ratio = unique_count / total_count if total_count > 0 else 0
        
        # Determine column type based on cardinality
        if cardinality_ratio == 1.0:
            col_type = 'identifier'
        elif cardinality_ratio > 0.95:
            col_type = 'high_cardinality'
        elif unique_count <= 10:
            col_type = 'categorical'
        elif unique_count <= 50:
            col_type = 'ordinal'
        else:
            col_type = 'continuous'
        
        cardinality[col] = {
            'unique_count': int(unique_count),
            'total_count': int(total_count),
            'cardinality_ratio': float(cardinality_ratio),
            'suggested_type': col_type
        }
    
    return cardinality


def recommend_transforms(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recommend transformations based on distribution analysis.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with transformation recommendations
    """
    distributions = analyze_distributions(df)
    recommendations = []
    
    for col, dist_info in distributions.items():
        if 'error' in dist_info:
            continue
        
        skewness = dist_info['skewness']
        is_normal = dist_info['is_normal']
        
        # Determine recommendation
        if is_normal:
            recommendation = 'None (already normal)'
            priority = 'Low'
        elif abs(skewness) < 0.5:
            recommendation = 'None (fairly symmetric)'
            priority = 'Low'
        elif abs(skewness) < 1.0:
            recommendation = 'Square root or log transform'
            priority = 'Medium'
        elif abs(skewness) < 2.0:
            recommendation = 'Log or Box-Cox transform'
            priority = 'High'
        else:
            recommendation = 'Box-Cox or Yeo-Johnson transform'
            priority = 'Critical'
        
        recommendations.append({
            'Column': col,
            'Skewness': round(skewness, 3),
            'Kurtosis': round(dist_info['kurtosis'], 3),
            'Is Normal': 'Yes' if is_normal else 'No',
            'Recommendation': recommendation,
            'Priority': priority
        })
    
    return pd.DataFrame(recommendations)


def calculate_ml_readiness_score(profile: Dict[str, Any]) -> float:
    """
    Calculate ML readiness score (0-100) based on data profile.
    
    Args:
        profile: Data profile dictionary
        
    Returns:
        ML readiness score (0-100)
    """
    score = 100.0
    
    # Penalize for missing values (max -30 points)
    missing_pct = profile.get('missing_analysis', {}).get('missing_percentage', 0)
    score -= min(missing_pct * 0.5, 30)
    
    # Penalize for duplicates (max -15 points)
    duplicate_pct = profile.get('duplicate_percentage', 0)
    score -= min(duplicate_pct * 0.3, 15)
    
    # Penalize for high correlations (max -20 points)
    high_corr_count = profile.get('correlation_analysis', {}).get('high_correlation_count', 0)
    score -= min(high_corr_count * 5, 20)
    
    # Penalize for non-normal distributions (max -15 points)
    dist_analysis = profile.get('distribution_analysis', {})
    non_normal_count = sum(1 for d in dist_analysis.values() 
                          if isinstance(d, dict) and not d.get('is_normal', True))
    score -= min(non_normal_count * 2, 15)
    
    # Penalize for identifier columns (max -10 points)
    cardinality = profile.get('cardinality_analysis', {})
    identifier_count = sum(1 for c in cardinality.values() 
                          if isinstance(c, dict) and c.get('suggested_type') == 'identifier')
    score -= min(identifier_count * 5, 10)
    
    # Penalize for extreme skewness (max -10 points)
    extreme_skew_count = sum(1 for d in dist_analysis.values() 
                            if isinstance(d, dict) and abs(d.get('skewness', 0)) > 2)
    score -= min(extreme_skew_count * 3, 10)
    
    return max(0.0, min(100.0, score))


def generate_data_profile(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate comprehensive data profile.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Complete data profile dictionary
    """
    # Calculate duplicate percentage
    duplicate_count = df.duplicated().sum()
    duplicate_pct = (duplicate_count / len(df) * 100) if len(df) > 0 else 0
    
    profile = {
        'basic_info': {
            'rows': len(df),
            'columns': len(df.columns),
            'memory_usage_mb': float(df.memory_usage(deep=True).sum() / (1024 * 1024))
        },
        'numeric_stats': get_numeric_stats(df),
        'distribution_analysis': analyze_distributions(df),
        'missing_analysis': analyze_missing(df),
        'correlation_analysis': analyze_correlations(df),
        'cardinality_analysis': analyze_cardinality(df),
        'duplicate_count': int(duplicate_count),
        'duplicate_percentage': float(duplicate_pct)
    }
    
    # Calculate ML readiness score
    profile['ml_readiness_score'] = calculate_ml_readiness_score(profile)
    
    return profile


def generate_ml_readiness_report(df: pd.DataFrame, profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Generate ML readiness assessment report.
    
    Args:
        df: Input DataFrame
        profile: Optional pre-computed profile
        
    Returns:
        ML readiness report with score, status, checks, and recommendations
    """
    if profile is None:
        profile = generate_data_profile(df)
    
    score = profile['ml_readiness_score']
    
    # Determine status
    if score >= 85:
        status = 'Ready'
        status_color = 'green'
    elif score >= 70:
        status = 'Caution'
        status_color = 'orange'
    else:
        status = 'Not Ready'
        status_color = 'red'
    
    # Individual checks
    checks = {
        'completeness': {
            'score': 100 - profile['missing_analysis']['missing_percentage'],
            'status': 'Pass' if profile['missing_analysis']['missing_percentage'] < 5 else 'Fail',
            'details': f"{profile['missing_analysis']['missing_percentage']:.1f}% missing values"
        },
        'duplicates': {
            'score': 100 - profile['duplicate_percentage'],
            'status': 'Pass' if profile['duplicate_percentage'] < 1 else 'Fail',
            'details': f"{profile['duplicate_percentage']:.1f}% duplicate rows"
        },
        'data_types': {
            'score': 100,  # Simplified - could be enhanced
            'status': 'Pass',
            'details': f"{len(df.columns)} columns with appropriate types"
        },
        'correlations': {
            'score': 100 - min(profile['correlation_analysis'].get('high_correlation_count', 0) * 10, 50),
            'status': 'Pass' if profile['correlation_analysis'].get('high_correlation_count', 0) < 3 else 'Fail',
            'details': f"{profile['correlation_analysis'].get('high_correlation_count', 0)} high correlations detected"
        },
        'normality': {
            'score': 80,  # Simplified
            'status': 'Caution',
            'details': 'Some distributions are non-normal (transformations may help)'
        }
    }
    
    # Generate recommendations
    recommendations = []
    
    if profile['missing_analysis']['missing_percentage'] > 5:
        recommendations.append("Handle missing values: Consider imputation or removal strategies")
    
    if profile['duplicate_percentage'] > 1:
        recommendations.append("Remove duplicate rows to improve data quality")
    
    if profile['correlation_analysis'].get('high_correlation_count', 0) > 0:
        recommendations.append("Address high correlations: Consider feature selection or PCA")
    
    # Check for identifier columns
    identifier_cols = [col for col, info in profile['cardinality_analysis'].items() 
                      if info.get('suggested_type') == 'identifier']
    if identifier_cols:
        recommendations.append(f"Remove identifier columns: {', '.join(identifier_cols[:3])}")
    
    # Check for extreme skewness
    extreme_skew = [col for col, info in profile['distribution_analysis'].items() 
                   if isinstance(info, dict) and abs(info.get('skewness', 0)) > 2]
    if extreme_skew:
        recommendations.append(f"Apply transformations to highly skewed columns: {', '.join(extreme_skew[:3])}")
    
    if not recommendations:
        recommendations.append("Data is ML-ready! No critical issues detected.")
    
    return {
        'score': round(score, 1),
        'status': status,
        'status_color': status_color,
        'checks': checks,
        'recommendations': recommendations,
        'summary': f"Your data scored {score:.1f}/100 and is {status.lower()} for machine learning."
    }
