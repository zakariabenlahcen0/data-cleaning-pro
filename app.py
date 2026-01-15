import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import time
from utils.logger import AuditLogger
from utils.docs_content import DOCS_USER_GUIDE, DOCS_TROUBLESHOOTING, DOCS_METHODS, DOCUMENTATION
from utils.code_generator import generate_pipeline_code

# Import new modules
from utils import profiling
from utils import validation
from utils import visualization
from utils import export as export_utils

# Import cleaning functions
from utils.cleaning import (
    calculate_data_quality_metrics, show_operation_feedback,
    remove_missing_rows, fill_missing_mean, fill_missing_median,
    fill_missing_mode, fill_missing_knn, fill_missing_simple_imputer,
    fill_missing_iterative, fill_missing_forward_fill, fill_missing_interpolate,
    fill_missing_mean_column, fill_missing_median_column, fill_missing_mode_column,
    fill_missing_forward_fill_column, remove_missing_rows_column,
    detect_outliers_iqr, detect_outliers_zscore, detect_outliers_isolation_forest,
    remove_outliers_iqr, remove_outliers_zscore, remove_outliers_isolation_forest,
    winsorize_outliers,
    onehot_encode, label_encode, ordinal_encode,
    remove_duplicates,
    standardize_scaler, minmax_scaler, robust_scaler,
    power_transform, quantile_transform, log_transform, sqrt_transform,
    power_transform_columns, quantile_transform_columns, log_transform_columns, sqrt_transform_columns,
    discretize_equal_width, discretize_equal_frequency, binarize,
    parse_datetime, extract_datetime_features,
    clean_text, clean_text_custom, clean_numeric_text, drop_columns,
    create_polynomial_features, create_interaction_features
)

st.set_page_config(
    page_title="📊 Data Cleaning Pro - Educational Edition",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📊 Data Cleaning Pro - Educational Edition")
st.write("Welcome to your data cleaning assistant!")

st.markdown('<div class="header-title">📊 Data Cleaning Pro - Educational Edition</div>', unsafe_allow_html=True)
st.markdown("*Professional data transformation with educational insights.*")

if 'history' not in st.session_state: st.session_state.history = []
if 'logger' not in st.session_state: 
    st.session_state.logger = AuditLogger()

if 'original_df' not in st.session_state: st.session_state.original_df = None
if 'quality_history' not in st.session_state: st.session_state.quality_history = []
if 'df' not in st.session_state: st.session_state.df = None
if 'current_file' not in st.session_state: st.session_state.current_file = "uploaded_data.csv"
if 'validator' not in st.session_state: st.session_state.validator = validation.DataValidator()
if 'data_profile' not in st.session_state: st.session_state.data_profile = None


def save_history(action_name="Action"):
    st.session_state.history.append({
        'df': st.session_state.df.copy(),
        'action': action_name,
        'timestamp': time.strftime("%H:%M:%S")
    })
    if len(st.session_state.history) > 10: st.session_state.history.pop(0)

def undo():
    if len(st.session_state.history) > 0:
        last_state = st.session_state.history.pop()
        st.session_state.df = last_state['df']
        st.success(f"✅ Undo successful! Reverted: {last_state['action']}")
        st.session_state.logger.log_event("Undo", "revert", {"reverted": last_state['action']}, st.session_state.df.shape, st.session_state.df.shape, 0, 0)
        time.sleep(1)
        st.rerun()
    else:
        st.warning("No history to undo!")

def safe_apply(function, action_name, *args, perform_rerun=True, **kwargs):
    save_history(action_name)
    start_time = time.time()
    initial_shape = st.session_state.df.shape
    initial_mem = st.session_state.df.memory_usage(deep=True).sum()
    
    try:
        new_df = function(st.session_state.df, *args, **kwargs)
        if new_df is None or new_df.empty: raise ValueError("Operation resulted in empty DataFrame.")

        st.session_state.df = new_df
        end_time = time.time()
        final_mem = new_df.memory_usage(deep=True).sum()
        
        st.session_state.logger.log_event(action_name, function.__name__, kwargs, initial_shape, new_df.shape, end_time - start_time, final_mem)
        
        q_metrics = calculate_data_quality_metrics(new_df)
        st.session_state.quality_history.append(q_metrics)

        if perform_rerun:
            st.success(f"✅ Success: {action_name}")
            time.sleep(0.5)
            st.rerun()
        else:
            return new_df 
        
    except Exception as e:
        st.session_state.history.pop() 
        error_msg = str(e)
        st.error(f"⚠️ Operation Failed: {error_msg}")
        st.session_state.logger.log_event(action_name, function.__name__, kwargs, initial_shape, initial_shape, time.time() - start_time, initial_mem, "Error", error_msg)
        return None

def display_operation_docs(section: str, operation: str):
    if section not in DOCUMENTATION: return
    ops = DOCUMENTATION[section].get("operations", {})
    doc = ops.get(operation)
    if not doc: return
    
    with st.expander(f"📚 Learn About {operation}", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**{doc.get('description')}**")
            if "formula" in doc: st.markdown("**Formula:**"); st.code(doc["formula"], language="text")
            if "when_to_use" in doc: st.info(f"**When to Use:** {doc['when_to_use']}")
        with c2:
            if "pros" in doc: st.markdown("**Pros ✅**"); [st.success(p) for p in doc["pros"]]
            if "cons" in doc: st.markdown("**Cons ❌**"); [st.warning(c) for c in doc["cons"]]
        
        if "real_world_examples" in doc:
            st.markdown("**🌐 Real-World Examples:**")
            for ex in doc["real_world_examples"]: st.write(f"- {ex}")

with st.sidebar:
    st.header("📈 Quick Stats")
    if st.session_state.df is not None:
        metrics = calculate_data_quality_metrics(st.session_state.df)
        c1, c2 = st.columns(2)
        with c1: 
            st.metric("Rows", metrics["total_rows"])
            st.metric("Missing", metrics["missing_cells"])
        with c2: 
            st.metric("Duplicates", metrics["duplicate_rows"])
            st.metric("Quality", f"{metrics['quality_score']}%")
        
        # Column Information
        st.divider()
        st.markdown("**📊 Column Info**")
        st.metric("Total Columns", metrics["total_columns"])
        
        # Data type breakdown
        dtype_counts = st.session_state.df.dtypes.value_counts()
        st.markdown("**Data Types:**")
        for dtype, count in dtype_counts.items():
            st.text(f"• {str(dtype)}: {count}")
    else: 
        st.info("Upload data to see stats")
    
    st.divider()
    if st.button("🔄 Reset Original", key='btn_reset_full'):
        st.session_state.pop('current_file', None)
        if st.session_state.original_df is not None:
            st.session_state.df = st.session_state.original_df.copy()
            st.session_state.quality_history = []
            st.rerun()
        else: st.rerun()
        
    if st.button("↩️ Undo", use_container_width=True, key='btn_undo'): undo()
    
    st.divider()
    st.markdown("**🐛 Debug Data**")
    if st.button("⚡ Load: Comp", key='dbg_comp'):
        try:
            test_df = pd.read_csv("data/comprehensive_test.csv")
            st.session_state.df = test_df; st.session_state.original_df = test_df.copy()
            st.session_state.history = []; st.session_state.quality_history = [calculate_data_quality_metrics(test_df)]
            st.session_state.logger = AuditLogger()
            st.rerun()
        except: st.error("File not found")

    if st.button("📅 Load: Dates", key='dbg_dates'):
        try:
            test_df = pd.read_csv("data/dates_test.csv")
            st.session_state.df = test_df; st.session_state.original_df = test_df.copy()
            st.session_state.history = []; st.session_state.quality_history = [calculate_data_quality_metrics(test_df)]
            st.session_state.logger = AuditLogger()
            st.rerun()
        except: st.error("File not found")

    if st.button("✂️ Load: Text", key='dbg_text'):
        try:
            test_df = pd.read_csv("data/text_test.csv")
            st.session_state.df = test_df; st.session_state.original_df = test_df.copy()
            st.session_state.history = []; st.session_state.quality_history = [calculate_data_quality_metrics(test_df)]
            st.session_state.logger = AuditLogger()
            st.rerun()
        except: st.error("File not found")

    if st.button("✅ Load: Boolean", key='dbg_bool'):
        try:
            test_df = pd.read_csv("data/boolean_test.csv")
            st.session_state.df = test_df; st.session_state.original_df = test_df.copy()
            st.session_state.history = []; st.session_state.quality_history = [calculate_data_quality_metrics(test_df)]
            st.session_state.logger = AuditLogger()
            st.rerun()
        except: st.error("File not found")

if 'df' not in st.session_state or st.session_state.df is None:
    uploaded_file = st.file_uploader("📁 Upload your CSV or Excel file", type=["csv", "xlsx", "xls"])
    if uploaded_file:
        try:
            if uploaded_file.name.endswith('.csv'): df_load = pd.read_csv(uploaded_file)
            else: df_load = pd.read_excel(uploaded_file)
            st.session_state.df = df_load
            st.session_state.original_df = df_load.copy()
            st.session_state.quality_history = [calculate_data_quality_metrics(df_load)]
            st.rerun()
        except Exception as e: st.error(f"Error loading file: {e}")
    st.info("👈 Use the Debug buttons in the sidebar for sample data.")
    st.stop()

df = st.session_state.df

tabs = st.tabs([
    "📊 Overview", "📈 Dashboard", "🔬 Profiling", "✅ Validation", "🎯 ML Readiness",
    "🆔 IDs & Types", "🔧 Missing", "⚠️ Outliers", 
    "⚡ Transform", "📦 Discretize", "📅 Date/Time", "🔬 Feat Eng", 
    "✂️ Text", "🧹 Duplicates", "📜 Audit", "📚 Guide", "📥 Export"
])

# TAB 0: OVERVIEW (Plus EDA)
with tabs[0]:
    st.header("📊 Data Overview")
    st.dataframe(df.head(), use_container_width=True)
    
    # Data Types Information
    st.subheader("📋 Data Types Information")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Column Data Types**")
        dtype_df = pd.DataFrame({
            'Column': df.dtypes.index,
            'Data Type': df.dtypes.values.astype(str),
            'Non-Null Count': df.count().values,
            'Null Count': df.isnull().sum().values
        })
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)
    
    with col2:
        st.markdown("**Data Type Summary**")
        type_counts = df.dtypes.value_counts()
        fig_types = px.pie(
            values=type_counts.values, 
            names=type_counts.index.astype(str),
            title="Distribution of Data Types"
        )
        st.plotly_chart(fig_types, use_container_width=True)
    
    # Statistical Summary
    st.subheader("📊 Data Summary Statistics")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols) > 0:
        summary_stats = df[numeric_cols].describe().T
        summary_stats['median'] = df[numeric_cols].median()
        summary_stats['variance'] = df[numeric_cols].var()
        summary_stats['skewness'] = df[numeric_cols].skew()
        
        # Reorder columns for better readability
        column_order = ['count', 'mean', 'median', 'std', 'variance', 'min', '25%', '50%', '75%', 'max', 'skewness']
        summary_stats = summary_stats[[col for col in column_order if col in summary_stats.columns]]
        
        st.dataframe(summary_stats.round(3), use_container_width=True)
    else:
        st.info("No numeric columns available for statistical summary.")
    
    # Simple EDA: Numeric Correlation
    st.subheader("🔍 Numeric Correlations (EDA)")
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr()
        fig = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', title="Correlation Heatmap")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough numeric columns for correlation.")

# TAB 1: DASHBOARD
with tabs[1]:
    st.header("📊 Quality Dashboard")
    if not st.session_state.quality_history:
        st.info("No transformations yet.")
    else:
        init = calculate_data_quality_metrics(st.session_state.original_df)
        last = st.session_state.quality_history[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Quality Score", f"{last['quality_score']}%", f"{last['quality_score'] - init['quality_score']:.1f}%")
        c2.metric("Missing", last['missing_cells'], f"{last['missing_cells'] - init['missing_cells']}")
        c3.metric("Duplicates", last['duplicate_rows'], f"{last['duplicate_rows'] - init['duplicate_rows']}")
        c4.metric("Rows Processed", last['total_rows'], f"{last['total_rows'] - init['total_rows']}")
        st.line_chart(pd.DataFrame({"Score": [x['quality_score'] for x in st.session_state.quality_history]}))

# TAB 2: PROFILING
with tabs[2]:
    st.header("🔬 Data Profiling")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        if st.button("🔍 Generate Complete Profile", use_container_width=True, type="primary"):
            with st.spinner("Analyzing data..."):
                st.session_state.data_profile = profiling.generate_data_profile(df)
                st.success("✅ Profile generated successfully!")
    
    with col2:
        if st.session_state.data_profile:
            ml_score = st.session_state.data_profile.get('ml_readiness_score', 0)
            st.metric("ML Readiness", f"{ml_score:.1f}/100", 
                     delta="Ready" if ml_score >= 85 else "Needs Work")
    
    if st.session_state.data_profile:
        profile = st.session_state.data_profile
        
        # Basic Info
        st.subheader("📊 Basic Information")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Rows", profile['basic_info']['rows'])
        with col2:
            st.metric("Total Columns", profile['basic_info']['columns'])
        with col3:
            st.metric("Memory (MB)", f"{profile['basic_info']['memory_usage_mb']:.2f}")
        
        # Distribution Analysis
        st.subheader("📈 Distribution Analysis")
        dist_recs = profiling.recommend_transforms(df)
        if not dist_recs.empty:
            st.dataframe(dist_recs, use_container_width=True, hide_index=True)
        
        # Correlation Analysis
        st.subheader("🔗 Correlation Analysis")
        corr_analysis = profile.get('correlation_analysis', {})
        if 'high_correlations' in corr_analysis and corr_analysis['high_correlations']:
            st.warning(f"⚠️ Found {len(corr_analysis['high_correlations'])} high correlations (>{corr_analysis['threshold']})")
            high_corr_df = pd.DataFrame(corr_analysis['high_correlations'])
            st.dataframe(high_corr_df, use_container_width=True, hide_index=True)
        else:
            st.success("✅ No concerning correlations detected")
        
        # Cardinality Analysis
        st.subheader("🎯 Cardinality Analysis")
        card_data = []
        for col, info in profile['cardinality_analysis'].items():
            card_data.append({
                'Column': col,
                'Unique Values': info['unique_count'],
                'Cardinality Ratio': f"{info['cardinality_ratio']:.2%}",
                'Suggested Type': info['suggested_type']
            })
        if card_data:
            st.dataframe(pd.DataFrame(card_data), use_container_width=True, hide_index=True)
    else:
        st.info("👆 Click 'Generate Complete Profile' to analyze your data")

# TAB 3: VALIDATION
with tabs[3]:
    st.header("✅ Data Validation")
    
    tab_learn, tab_validate, tab_drift = st.tabs(["Learn Schema", "Validate Data", "Detect Drift"])
    
    with tab_learn:
        st.subheader("📚 Learn Schema from Clean Data")
        st.info("Use this after cleaning your data to create a validation schema for future datasets")
        
        if st.button("🎓 Learn Schema from Current Data", type="primary"):
            with st.spinner("Learning schema..."):
                st.session_state.validator.learn_schema(df)
                st.success("✅ Schema learned successfully!")
                
                # Show schema summary
                summary = st.session_state.validator.get_schema_summary()
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Columns", summary['total_columns'])
                with col2:
                    st.metric("Numeric Columns", len(summary['numeric_columns']))
                with col3:
                    st.metric("Categorical Columns", len(summary['categorical_columns']))
        
        if st.session_state.validator.schema:
            st.subheader("📋 Current Schema")
            summary = st.session_state.validator.get_schema_summary()
            st.json(summary)
            
            # Export schema
            if st.button("💾 Export Schema as JSON"):
                schema_json = st.session_state.validator.export_schema()
                st.download_button(
                    "Download Schema",
                    data=export_utils.export_schema_json(schema_json),
                    file_name="data_schema.json",
                    mime="application/json"
                )
    
    with tab_validate:
        st.subheader("🔍 Validate Data Against Schema")
        
        if not st.session_state.validator.schema:
            st.warning("⚠️ No schema learned yet. Please learn a schema first.")
        else:
            if st.button("✓ Validate Current Data", type="primary"):
                with st.spinner("Validating..."):
                    result = st.session_state.validator.validate(df)
                    
                    if result['valid']:
                        st.success("✅ Data is valid!")
                    else:
                        st.error(f"❌ Validation failed with {result['summary']['total_errors']} errors")
                    
                    # Show summary
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Errors", result['summary']['total_errors'])
                    with col2:
                        st.metric("Warnings", result['summary']['total_warnings'])
                    with col3:
                        st.metric("Columns Validated", result['summary']['columns_validated'])
                    
                    # Show errors
                    if result['errors']:
                        st.subheader("❌ Errors")
                        for error in result['errors']:
                            st.error(error)
                    
                    # Show warnings
                    if result['warnings']:
                        st.subheader("⚠️ Warnings")
                        for warning in result['warnings']:
                            st.warning(warning)
    
    with tab_drift:
        st.subheader("🔄 Detect Data Drift")
        
        if not st.session_state.validator.schema:
            st.warning("⚠️ No schema learned yet. Please learn a schema first.")
        else:
            if st.button("🔍 Detect Drift", type="primary"):
                with st.spinner("Analyzing drift..."):
                    drift_result = st.session_state.validator.detect_drift(df)
                    
                    if drift_result.get('has_drift'):
                        st.warning(f"⚠️ Drift detected in {len(drift_result['drift_columns'])} columns")
                        
                        for col in drift_result['drift_columns']:
                            with st.expander(f"📊 {col}"):
                                st.json(drift_result['drift_details'][col])
                    else:
                        st.success("✅ No significant drift detected")

# TAB 4: ML READINESS
with tabs[4]:
    st.header("🎯 ML Readiness Assessment")
    
    if st.button("📊 Generate ML Readiness Report", type="primary", use_container_width=True):
        with st.spinner("Analyzing ML readiness..."):
            if not st.session_state.data_profile:
                st.session_state.data_profile = profiling.generate_data_profile(df)
            
            ml_report = profiling.generate_ml_readiness_report(df, st.session_state.data_profile)
            st.session_state.ml_report = ml_report
    
    if 'ml_report' in st.session_state and st.session_state.ml_report:
        report = st.session_state.ml_report
        
        # Overall Score
        score = report['score']
        status = report['status']
        
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.metric("ML Readiness Score", f"{score}/100", delta=status)
        with col2:
            if status == 'Ready':
                st.success(f"✅ {status}")
            elif status == 'Caution':
                st.warning(f"⚠️ {status}")
            else:
                st.error(f"❌ {status}")
        
        st.info(report['summary'])
        
        # Individual Checks
        st.subheader("📋 Individual Checks")
        checks_data = []
        for check_name, check_info in report['checks'].items():
            checks_data.append({
                'Check': check_name.replace('_', ' ').title(),
                'Score': f"{check_info['score']:.1f}/100",
                'Status': check_info['status'],
                'Details': check_info['details']
            })
        
        checks_df = pd.DataFrame(checks_data)
        st.dataframe(checks_df, use_container_width=True, hide_index=True)
        
        # Recommendations
        st.subheader("💡 Recommendations")
        for i, rec in enumerate(report['recommendations'], 1):
            if "ready" in rec.lower():
                st.success(f"{i}. {rec}")
            else:
                st.warning(f"{i}. {rec}")
    else:
        st.info("👆 Click 'Generate ML Readiness Report' to assess your data")

# TAB 5: IDs & TYPES
with tabs[5]:
    st.header("🆔 IDs & Type Conversion")
    tab_id, tab_type = st.tabs(["ID Management", "Type Conversion"])
    
    with tab_id:
        potential_ids = [c for c in df.columns if df[c].nunique() == len(df)]
        st.warning(f"Detected {len(potential_ids)} potential ID columns.")
        to_remove = st.multiselect("Select IDs to Remove:", potential_ids, default=potential_ids, key='multi_id_remove')
        
        if st.button("Trash Selected IDs", key='btn_rm_ids'):
            if to_remove:
                d_old = df.copy()
                d_new = safe_apply(lambda d: d.drop(columns=to_remove), "Remove IDs", perform_rerun=False)
                if d_new is not None: show_operation_feedback(d_old, d_new, "Remove IDs")
            else:
                st.warning("No IDs selected.")

    with tab_type:
        st.info("Convert column data types manually.")
        ct_col = st.selectbox("Column:", df.columns, key='sel_type_col')
        ct_type = st.selectbox("Convert To:", ["Numeric", "String", "DateTime"], key='sel_type_target')
        
        if st.button("Convert Type", key='btn_convert_type'):
            d_old = df.copy()
            
            def convert_func(d, c, t):
                if t == "Numeric": return d.assign(**{c: pd.to_numeric(d[c], errors='coerce')})
                elif t == "String": return d.assign(**{c: d[c].astype(str)})
                elif t == "DateTime": return d.assign(**{c: pd.to_datetime(d[c], errors='coerce')})
                return d
                
            d_new = safe_apply(convert_func, f"Convert to {ct_type}", c=ct_col, t=ct_type, perform_rerun=False)
            if d_new is not None: show_operation_feedback(d_old, d_new, "Type Convert")

# TAB 6: MISSING
with tabs[6]:
    st.header("🔧 Missing Values")
    
    # Show missing values summary
    missing_summary = df.isnull().sum()
    missing_summary = missing_summary[missing_summary > 0]
    
    if len(missing_summary) > 0:
        st.subheader("📊 Missing Values Summary")
        col1, col2 = st.columns(2)
        with col1:
            st.dataframe(missing_summary.to_frame(name='Missing Count'), use_container_width=True)
        with col2:
            fig_missing = px.bar(
                x=missing_summary.index, 
                y=missing_summary.values,
                labels={'x': 'Column', 'y': 'Missing Count'},
                title="Missing Values by Column"
            )
            st.plotly_chart(fig_missing, use_container_width=True)
    else:
        st.success("✅ No missing values in the dataset!")
    
    st.divider()
    st.subheader("🔧 Apply Missing Value Strategy")
    
    # Column selection
    cols_with_missing = [col for col in df.columns if df[col].isnull().any()]
    
    if len(cols_with_missing) > 0:
        apply_to = st.radio("Apply to:", ["All Columns", "Specific Columns"], key='radio_missing_scope', horizontal=True)
        
        selected_cols = None
        if apply_to == "Specific Columns":
            selected_cols = st.multiselect("Select Columns:", cols_with_missing, default=cols_with_missing[:1], key='multi_missing_cols')
        
        strat = st.selectbox("Strategy:", [
            "Mean", "Median", "Mode", "Drop Rows", "Forward Fill",
            "KNN Imputation", "MICE (Iterative)"
        ], key='sel_missing')
        
        # Advanced parameters for KNN and MICE
        knn_neighbors = 5
        mice_iterations = 10
        
        if strat == "KNN Imputation":
            st.info("📚 **KNN Imputation**: Uses K-Nearest Neighbors to estimate missing values based on similar rows.")
            knn_neighbors = st.slider("Number of Neighbors (k):", min_value=1, max_value=20, value=5, key='knn_n')
        
        if strat == "MICE (Iterative)":
            st.info("📚 **MICE**: Multivariate Imputation by Chained Equations - models each feature with missing values as a function of other features.")
            mice_iterations = st.slider("Max Iterations:", min_value=5, max_value=50, value=10, key='mice_iter')
        
        if st.button("Apply Strategy", key='btn_miss'):
            d_old = df.copy()
            
            if apply_to == "All Columns":
                func_map = {
                    "Mean": fill_missing_mean, 
                    "Median": fill_missing_median, 
                    "Mode": fill_missing_mode, 
                    "Drop Rows": remove_missing_rows, 
                    "Forward Fill": fill_missing_forward_fill,
                    "KNN Imputation": lambda d: fill_missing_knn(d, n_neighbors=knn_neighbors),
                    "MICE (Iterative)": lambda d: fill_missing_iterative(d, max_iter=mice_iterations)
                }
                d_new = safe_apply(func_map[strat], f"Fill {strat} (All)", perform_rerun=False)
            else:
                if selected_cols:
                    if strat in ["KNN Imputation", "MICE (Iterative)"]:
                        # For advanced methods, we need to apply to all numeric columns
                        st.warning("⚠️ KNN and MICE work on all numeric columns. Applying to entire dataset.")
                        if strat == "KNN Imputation":
                            d_new = safe_apply(lambda d: fill_missing_knn(d, n_neighbors=knn_neighbors), 
                                             f"KNN Imputation (k={knn_neighbors})", perform_rerun=False)
                        else:
                            d_new = safe_apply(lambda d: fill_missing_iterative(d, max_iter=mice_iterations), 
                                             f"MICE (iter={mice_iterations})", perform_rerun=False)
                    else:
                        func_map = {
                            "Mean": fill_missing_mean_column, 
                            "Median": fill_missing_median_column, 
                            "Mode": fill_missing_mode_column, 
                            "Drop Rows": remove_missing_rows_column, 
                            "Forward Fill": fill_missing_forward_fill_column
                        }
                        d_new = safe_apply(func_map[strat], f"Fill {strat} ({', '.join(selected_cols)})", columns=selected_cols, perform_rerun=False)
                else:
                    st.warning("Please select at least one column!")
                    d_new = None
                    
            if d_new is not None: 
                show_operation_feedback(d_old, d_new, strat)
    else:
        st.info("No columns with missing values to process.")

# TAB 7: OUTLIERS
with tabs[7]:
    st.header("⚠️ Outliers")
    
    # Boxplot Visualization
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) > 0:
        st.subheader("📊 Enhanced Outlier Visualization")
        
        # Column and method selector
        col1, col2 = st.columns(2)
        with col1:
            viz_col = st.selectbox("Select column to visualize:", numeric_cols, key='sel_viz_col')
        with col2:
            viz_method = st.selectbox("Detection method:", ['iqr', 'zscore'], key='sel_viz_method')
        
        if viz_col:
            # Use enhanced visualization
            viz_result = visualization.visualize_outliers(df, viz_col, method=viz_method)
            
            if 'error' not in viz_result:
                # Display the visualization
                st.plotly_chart(viz_result['figure'], use_container_width=True)
                
                # Display statistics
                st.subheader("📊 Outlier Statistics")
                stats = viz_result['statistics']
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Values", stats['total_values'])
                with col2:
                    st.metric("Outliers", stats['outlier_count'])
                with col3:
                    st.metric("Outlier %", f"{stats['outlier_percentage']:.2f}%")
                with col4:
                    st.metric("Normal Values", stats['normal_count'])
                
                # Show bounds if available
                if 'lower_bound' in stats and 'upper_bound' in stats:
                    st.info(f"**Bounds:** Lower = {stats['lower_bound']:.2f}, Upper = {stats['upper_bound']:.2f}")
                
                # Display recommendation
                severity = viz_result['severity']
                recommendation = viz_result['recommendation']
                
                if severity == 'low':
                    st.success(f"✅ {recommendation}")
                elif severity == 'medium':
                    st.info(f"ℹ️ {recommendation}")
                elif severity == 'high':
                    st.warning(f"⚠️ {recommendation}")
                else:
                    st.error(f"🚨 {recommendation}")
            else:
                st.error(viz_result['error'])
    else:
        st.warning("No numeric columns available for outlier analysis.")
    
    st.divider()
    st.subheader("🔧 Remove Outliers")
    
    if len(numeric_cols) > 0:
        # Column selection for outlier removal
        apply_to = st.radio("Apply to:", ["All Numeric Columns", "Specific Columns"], key='radio_outlier_scope', horizontal=True)
        
        selected_cols = None
        if apply_to == "Specific Columns":
            selected_cols = st.multiselect("Select Columns:", numeric_cols, default=numeric_cols[:1], key='multi_outlier_cols')
        
        method = st.selectbox("Method:", ["IQR", "Z-Score", "Isolation Forest"], key='sel_out')
        
        if st.button("Remove Outliers", key='btn_out'):
            d_old = df.copy()
            
            if apply_to == "All Numeric Columns":
                func_map = {
                    "IQR": remove_outliers_iqr, 
                    "Z-Score": remove_outliers_zscore, 
                    "Isolation Forest": remove_outliers_isolation_forest
                }
                d_new = safe_apply(func_map[method], f"Remove Outliers {method} (All)", perform_rerun=False)
            else:
                if selected_cols:
                    func_map = {
                        "IQR": remove_outliers_iqr, 
                        "Z-Score": remove_outliers_zscore
                    }
                    if method == "Isolation Forest":
                        st.warning("Isolation Forest applies to all numeric columns. Using IQR instead for selected columns.")
                        d_new = safe_apply(remove_outliers_iqr, f"Remove Outliers IQR ({', '.join(selected_cols)})", columns=selected_cols, perform_rerun=False)
                    else:
                        d_new = safe_apply(func_map[method], f"Remove Outliers {method} ({', '.join(selected_cols)})", columns=selected_cols, perform_rerun=False)
                else:
                    st.warning("Please select at least one column!")
                    d_new = None
                    
            if d_new is not None: 
                show_operation_feedback(d_old, d_new, method)
    else:
        st.info("No numeric columns available for outlier removal.")

# TAB 8: TRANSFORM
with tabs[8]:
    st.header("⚡ Transformations, Encoding & Scaling")
    
    # Create sub-tabs for better organization
    transform_tabs = st.tabs(["🔄 Transformations", "🏷️ Encoding", "📏 Scaling"])
    
    # SUB-TAB 1: TRANSFORMATIONS
    with transform_tabs[0]:
        st.subheader("🔄 Data Transformations")
        st.info("💡 Transformations modify the distribution of numeric data to make it more suitable for machine learning.")
        
        # Get numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) > 0:
            # Transformation method selection
            doc_data = DOCUMENTATION["Transform"]["operations"]
            op = st.selectbox("Transformation Method:", list(doc_data.keys()), key='sel_trans')
            display_operation_docs("Transform", op)
            
            # Column selection
            st.markdown("**Select Columns to Transform:**")
            selected_transform_cols = st.multiselect(
                "Choose numeric columns:",
                numeric_cols,
                default=numeric_cols[:1] if len(numeric_cols) > 0 else [],
                key='multi_transform_cols',
                help="Select one or more numeric columns to apply the transformation"
            )
            
            if selected_transform_cols:
                st.success(f"✅ Will transform: {', '.join(selected_transform_cols)}")
            else:
                st.warning("⚠️ No columns selected. Please select at least one column.")
            
            if st.button("Apply Transformation", key='btn_trans'):
                if selected_transform_cols:
                    d_old = df.copy()
                    func_map = {
                        "Log Transform": log_transform_columns,
                        "Power Transform": power_transform_columns,
                        "Quantile Transform": quantile_transform_columns,
                        "Sqrt Transform": sqrt_transform_columns
                    }
                    d_new = safe_apply(
                        func_map[op], 
                        f"{op} ({', '.join(selected_transform_cols)})", 
                        columns=selected_transform_cols,
                        perform_rerun=False
                    )
                    if d_new is not None: 
                        show_operation_feedback(d_old, d_new, op)
                else:
                    st.warning("Please select at least one column!")
        else:
            st.warning("No numeric columns found in the dataset.")
    
    # SUB-TAB 2: ENCODING
    with transform_tabs[1]:
        st.subheader("🏷️ Categorical Encoding")
        st.info("💡 Encoding converts categorical (text) data into numeric format for machine learning.")
        
        # Get categorical columns (including boolean)
        categorical_cols = df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
        
        if len(categorical_cols) > 0:
            encoding_type = st.selectbox("Encoding Method:", [
                "OneHot Encoding",
                "Label Encoding", 
                "Ordinal Encoding"
            ], key='sel_encoding')
            
            # Documentation for each method
            if encoding_type == "OneHot Encoding":
                st.markdown("""
                **OneHot Encoding**: Creates binary columns for each unique value.
                - ✅ Best for: Nominal categories (no order), few unique values
                - ❌ Avoid: High cardinality (many unique values)
                - Example: Color → Color_Red, Color_Blue, Color_Green
                """)
            elif encoding_type == "Label Encoding":
                st.markdown("""
                **Label Encoding**: Assigns integer to each unique value.
                - ✅ Best for: Ordinal categories (has order), tree-based models
                - ⚠️ Caution: May imply false ordering
                - Example: Size → Small=0, Medium=1, Large=2
                """)
            else:
                st.markdown("""
                **Ordinal Encoding**: Similar to Label but preserves order.
                - ✅ Best for: Ordered categories
                - Example: Education → High School=0, Bachelor=1, Master=2, PhD=3
                """)
            
            selected_encode_cols = st.multiselect(
                "Select Categorical Columns:", 
                categorical_cols, 
                default=categorical_cols[:1] if len(categorical_cols) > 0 else [],
                key='multi_encode_cols'
            )
            
            if st.button("Apply Encoding", key='btn_encode'):
                if selected_encode_cols:
                    d_old = df.copy()
                    
                    if encoding_type == "OneHot Encoding":
                        d_new = safe_apply(onehot_encode, f"OneHot Encode ({', '.join(selected_encode_cols)})", 
                                         columns=selected_encode_cols, perform_rerun=False)
                    elif encoding_type == "Label Encoding":
                        # Label encoding returns tuple, we need to handle it
                        def apply_label_encode(d, cols):
                            result, encoders = label_encode(d, cols)
                            return result
                        d_new = safe_apply(apply_label_encode, f"Label Encode ({', '.join(selected_encode_cols)})", 
                                         cols=selected_encode_cols, perform_rerun=False)
                    else:  # Ordinal
                        d_new = safe_apply(ordinal_encode, f"Ordinal Encode ({', '.join(selected_encode_cols)})", 
                                         columns=selected_encode_cols, perform_rerun=False)
                    
                    if d_new is not None: 
                        show_operation_feedback(d_old, d_new, encoding_type)
                else:
                    st.warning("Please select at least one column!")
        else:
            st.warning("No categorical columns found in the dataset.")
    
    # SUB-TAB 3: SCALING
    with transform_tabs[2]:
        st.subheader("📏 Feature Scaling")
        st.info("💡 Scaling normalizes numeric features to similar ranges for better ML performance.")
        
        # Get numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) > 0:
            scaling_type = st.selectbox("Scaling Method:", [
                "StandardScaler (Z-score)",
                "MinMaxScaler (0-1)", 
                "RobustScaler (Outlier-resistant)"
            ], key='sel_scaling')
            
            # Documentation for each method
            if scaling_type == "StandardScaler (Z-score)":
                st.markdown("""
                **StandardScaler**: Standardizes features to zero mean and unit variance.
                - ✅ Best for: Normally distributed data, algorithms sensitive to scale (SVM, Neural Networks)
                - Formula: (x - mean) / std
                - Result: Mean=0, Std=1
                """)
            elif scaling_type == "MinMaxScaler (0-1)":
                st.markdown("""
                **MinMaxScaler**: Scales features to a fixed range [0, 1].
                - ✅ Best for: Bounded features, Neural Networks
                - ❌ Sensitive to: Outliers
                - Formula: (x - min) / (max - min)
                """)
            else:
                st.markdown("""
                **RobustScaler**: Uses median and IQR, resistant to outliers.
                - ✅ Best for: Data with outliers
                - Formula: (x - median) / IQR
                - Result: Robust to extreme values
                """)
            
            selected_scale_cols = st.multiselect(
                "Select Numeric Columns:", 
                numeric_cols, 
                default=numeric_cols[:1] if len(numeric_cols) > 0 else [],
                key='multi_scale_cols'
            )
            
            if st.button("Apply Scaling", key='btn_scale'):
                if selected_scale_cols:
                    d_old = df.copy()
                    
                    if scaling_type == "StandardScaler (Z-score)":
                        d_new = safe_apply(standardize_scaler, f"StandardScaler ({', '.join(selected_scale_cols)})", 
                                         columns=selected_scale_cols, perform_rerun=False)
                    elif scaling_type == "MinMaxScaler (0-1)":
                        d_new = safe_apply(minmax_scaler, f"MinMaxScaler ({', '.join(selected_scale_cols)})", 
                                         columns=selected_scale_cols, perform_rerun=False)
                    else:  # RobustScaler
                        d_new = safe_apply(robust_scaler, f"RobustScaler ({', '.join(selected_scale_cols)})", 
                                         columns=selected_scale_cols, perform_rerun=False)
                    
                    if d_new is not None: 
                        show_operation_feedback(d_old, d_new, scaling_type)
                else:
                    st.warning("Please select at least one column!")
        else:
            st.warning("No numeric columns found in the dataset.")

# TAB 9: DISCRETIZE
with tabs[9]:
    st.header("📦 Discretization")
    doc_data = DOCUMENTATION["Discretize"]["operations"]
    op = st.selectbox("Method:", list(doc_data.keys()), key='sel_disc')
    display_operation_docs("Discretize", op)
    col = st.selectbox("Column:", df.select_dtypes(np.number).columns, key='col_disc')
    if st.button("Apply Discretization", key='btn_disc'):
        d_old = df.copy()
        args = {}
        if op == "Binarize": args['threshold'] = st.number_input("Threshold", key='num_bin')
        func_map = {"Equal Width": discretize_equal_width, "Equal Frequency": discretize_equal_frequency, "Binarize": binarize}
        d_new = safe_apply(func_map[op], op, column=col, perform_rerun=False, **args)
        if d_new is not None: show_operation_feedback(d_old, d_new, op)

# TAB 10: DATE
with tabs[10]:
    st.header("📅 Date/Time")
    doc_data = DOCUMENTATION["Date/Time"]["operations"]
    op = st.selectbox("Action:", list(doc_data.keys()), key='sel_date')
    display_operation_docs("Date/Time", op)
    col = st.selectbox("Date Column:", df.columns, key='col_date')
    if st.button("Apply Date Op", key='btn_date'):
        d_old = df.copy()
        if op == "Parse DateTime": d_new = safe_apply(parse_datetime, op, columns=[col], perform_rerun=False)
        else: d_new = safe_apply(extract_datetime_features, op, col=col, perform_rerun=False)
        if d_new is not None: show_operation_feedback(d_old, d_new, op)

# TAB 11: FEAT ENG
with tabs[11]:
    st.header("🔬 Feature Engineering")
    
    # Create sub-tabs for feature creation and column management
    feat_tabs = st.tabs(["➕ Create Features", "🗑️ Drop Columns"])
    
    # SUB-TAB 1: CREATE FEATURES
    with feat_tabs[0]:
        st.subheader("➕ Create New Features")
        doc_data = DOCUMENTATION["Feat Eng"]["operations"]
        op = st.selectbox("Feature:", list(doc_data.keys()), key='sel_feat')
        display_operation_docs("Feat Eng", op)
        if op == "Interaction":
            c1 = st.selectbox("Col A", df.select_dtypes(np.number).columns, key='c1_feat')
            c2 = st.selectbox("Col B", df.select_dtypes(np.number).columns, key='c2_feat')
            if st.button("Create", key='btn_feat_int'):
                d_old = df.copy()
                d_new = safe_apply(create_interaction_features, op, col1=c1, col2=c2, perform_rerun=False)
                if d_new is not None: show_operation_feedback(d_old, d_new, op)
        elif op == "Polynomial":
            if st.button("Create Poly", key='btn_feat_poly'):
                d_old = df.copy()
                d_new = safe_apply(create_polynomial_features, op, perform_rerun=False)
                if d_new is not None: show_operation_feedback(d_old, d_new, op)
    
    # SUB-TAB 2: DROP COLUMNS
    with feat_tabs[1]:
        st.subheader("🗑️ Drop Columns")
        st.info("💡 Remove unwanted columns from your dataset. This is useful for removing irrelevant features or columns with too many missing values.")
        
        if len(df.columns) > 0:
            st.markdown(f"**Current Dataset**: {len(df.columns)} columns, {len(df)} rows")
            
            # Show column info
            col_info = []
            for col in df.columns:
                col_info.append({
                    'Column': col,
                    'Type': str(df[col].dtype),
                    'Missing': df[col].isnull().sum(),
                    'Missing %': f"{(df[col].isnull().sum() / len(df) * 100):.1f}%",
                    'Unique': df[col].nunique()
                })
            
            col_info_df = pd.DataFrame(col_info)
            st.dataframe(col_info_df, use_container_width=True, hide_index=True)
            
            st.divider()
            
            # Column selection for dropping
            cols_to_drop = st.multiselect(
                "Select Columns to Drop:",
                df.columns.tolist(),
                key='multi_drop_cols',
                help="Select one or more columns to remove from the dataset"
            )
            
            if cols_to_drop:
                st.warning(f"⚠️ You are about to drop {len(cols_to_drop)} column(s): {', '.join(cols_to_drop)}")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Columns Before", len(df.columns))
                with col2:
                    st.metric("Columns After", len(df.columns) - len(cols_to_drop))
            
            if st.button("🗑️ Drop Selected Columns", key='btn_drop_cols', type='primary' if cols_to_drop else 'secondary'):
                if cols_to_drop:
                    d_old = df.copy()
                    d_new = safe_apply(drop_columns, f"Drop Columns ({', '.join(cols_to_drop)})", 
                                     columns=cols_to_drop, perform_rerun=False)
                    if d_new is not None:
                        show_operation_feedback(d_old, d_new, "Drop Columns")
                else:
                    st.warning("Please select at least one column to drop!")
        else:
            st.error("No columns available in the dataset.")

# TAB 12: TEXT
with tabs[12]:
    st.header("✂️ Text Cleaning")
    
    # Get text columns
    text_cols = df.select_dtypes('object').columns.tolist()
    
    # Check if there are numeric columns that might need cleaning
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 0:
        st.warning(f"⚠️ **Note**: {len(numeric_cols)} numeric column(s) detected. If they contain text (e.g., '70 years'), use **'Clean Numeric Text'** mode instead to preserve decimal points.")
    
    if len(text_cols) > 0:
        st.subheader("🔧 Text Cleaning Options")
        
        # Create three modes: Quick Clean, Custom Clean, and Clean Numeric Text
        clean_mode = st.radio("Cleaning Mode:", [
            "Quick Clean (All Operations)", 
            "Custom Clean (Choose Operations)",
            "Clean Numeric Text (Extract Numbers)"
        ], key='radio_text_mode', horizontal=False)
        
        c = st.selectbox("Text Column:", text_cols, key='col_text')
        
        if clean_mode == "Quick Clean (All Operations)":
            st.info("💡 **Quick Clean** applies all operations: lowercase, strip whitespace, remove punctuation, and remove extra spaces.")
            
            doc_data = DOCUMENTATION["Text"]["operations"]
            op = st.selectbox("Text Op:", list(doc_data.keys()), key='sel_text')
            display_operation_docs("Text", op)
            
            if st.button("Apply Quick Clean", key='btn_text_quick'):
                d_old = df.copy()
                d_new = safe_apply(clean_text, op, column=c, perform_rerun=False)
                if d_new is not None: show_operation_feedback(d_old, d_new, op)
        
        elif clean_mode == "Custom Clean (Choose Operations)":  # Custom Clean
            st.info("💡 **Custom Clean** lets you choose which operations to apply individually.")
            
            st.markdown("**Select Operations to Apply:**")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("**Basic Operations:**")
                do_lowercase = st.checkbox("Convert to Lowercase", value=False, key='chk_lowercase',
                                          help="Convert all text to lowercase (e.g., 'Hello' → 'hello')")
                do_strip = st.checkbox("Strip Whitespace", value=False, key='chk_strip',
                                      help="Remove leading and trailing spaces")
                do_remove_spaces = st.checkbox("Remove Extra Spaces", value=False, key='chk_spaces',
                                              help="Replace multiple spaces with single space")
            
            with col2:
                st.markdown("**Character Removal:**")
                do_remove_punct = st.checkbox("Remove Punctuation Only", value=False, key='chk_punct',
                                             help="Remove punctuation marks: . , ! ? ; : ' \" ( ) [ ] { } -")
                do_remove_special = st.checkbox("Remove Special Characters", value=False, key='chk_special',
                                               help="Remove ALL non-alphanumeric characters (keeps only letters, numbers, spaces)")
            
            with col3:
                st.markdown("**Info:**")
                st.caption("✅ **Punctuation**: Removes only common punctuation marks")
                st.caption("✅ **Special Chars**: Removes everything except letters, numbers, and spaces")
                st.caption("⚠️ You can select both or just one")
            
            # Show preview of what will be applied
            operations = []
            if do_lowercase: operations.append("Lowercase")
            if do_strip: operations.append("Strip Whitespace")
            if do_remove_punct: operations.append("Remove Punctuation")
            if do_remove_special: operations.append("Remove Special Characters")
            if do_remove_spaces: operations.append("Remove Extra Spaces")
            
            if operations:
                st.success(f"✅ Will apply: {', '.join(operations)}")
            else:
                st.warning("⚠️ No operations selected. Text will remain unchanged.")
            
            if st.button("Apply Custom Clean", key='btn_text_custom'):
                if operations:
                    d_old = df.copy()
                    d_new = safe_apply(
                        clean_text_custom, 
                        f"Custom Text Clean ({', '.join(operations)})",
                        column=c,
                        lowercase=do_lowercase,
                        strip=do_strip,
                        remove_punctuation=do_remove_punct,
                        remove_special_chars=do_remove_special,
                        remove_extra_spaces=do_remove_spaces,
                        perform_rerun=False
                    )
                    if d_new is not None: 
                        show_operation_feedback(d_old, d_new, "Custom Text Clean")
                else:
                    st.warning("Please select at least one operation!")
        
        elif clean_mode == "Clean Numeric Text (Extract Numbers)":  # Clean Numeric Text (Extract Numbers)
            st.info("💡 **Clean Numeric Text** extracts numeric values from text-contaminated columns like '70 years' → '70' or '$1,500.50' → '1500.50'")
            
            # Allow ALL columns (object and numeric) for this operation
            all_cols = df.columns.tolist()
            c = st.selectbox("Column to Clean:", all_cols, key='col_numeric_text')
            
            st.markdown("**Select what to remove:**")
            col1, col2 = st.columns(2)
            
            with col1:
                remove_currency = st.checkbox("Remove Currency Symbols ($, €, £)", value=True, key='chk_currency',
                                             help="Removes $, €, £, ¥, ₹ symbols")
                remove_units = st.checkbox("Remove Units (years, kg, m, etc.)", value=True, key='chk_units',
                                           help="Removes common units like 'years', 'kg', 'm', 'cm', etc.")
            
            with col2:
                remove_thousands = st.checkbox("Remove Thousands Separator (,)", value=True, key='chk_thousands',
                                              help="Removes commas from numbers like 1,500 → 1500")
            
            # Advanced: Custom pattern
            with st.expander("🔧 Advanced: Custom Pattern"):
                custom_pattern = st.text_input("Custom Regex Pattern to Remove:", 
                                               placeholder="e.g., [a-zA-Z]+",
                                               key='txt_custom_pattern',
                                               help="Advanced: Enter a regex pattern to remove custom text")
            
            # Preview
            operations = []
            if remove_currency: operations.append("Currency")
            if remove_units: operations.append("Units")
            if remove_thousands: operations.append("Thousands Sep")
            if custom_pattern: operations.append(f"Custom: {custom_pattern}")
            
            if operations:
                st.success(f"✅ Will remove: {', '.join(operations)}")
            
            # Example
            st.markdown("**Examples:**")
            st.code('''
"70 years" → "70"
"$1,500.50" → "1500.50"
"25 kg" → "25"
            ''')
            
            if st.button("Apply Numeric Text Cleaning", key='btn_numeric_text'):
                d_old = df.copy()
                d_new = safe_apply(
                    clean_numeric_text,
                    f"Clean Numeric Text ({c})",
                    column=c,
                    remove_currency=remove_currency,
                    remove_units=remove_units,
                    remove_thousands_sep=remove_thousands,
                    custom_pattern=custom_pattern if custom_pattern else None,
                    perform_rerun=False
                )
                if d_new is not None:
                    show_operation_feedback(d_old, d_new, "Clean Numeric Text")
                    st.info("💡 **Next Step**: Go to '🆔 IDs & Types' tab → 'Type Conversion' to convert this column to Numeric type")
    else:
        st.warning("No text columns found in the dataset.")

# TAB 13: DUPLICATES
with tabs[13]:
    st.header("🧹 Duplicates")
    display_operation_docs("Duplicates", "Remove Duplicates")
    if st.button("Remove Duplicates", key='btn_dupe'):
        d_old = df.copy()
        d_new = safe_apply(remove_duplicates, "Remove Duplicates", perform_rerun=False)
        if d_new is not None: show_operation_feedback(d_old, d_new, "Dedupe")

# TAB 14: AUDIT
with tabs[14]:
    st.header("📜 Audit Trail"); st.dataframe(st.session_state.logger.get_logs_df(), use_container_width=True)
# TAB 15: GUIDE
with tabs[15]:
    st.header("📚 User Guide"); st.markdown(DOCS_USER_GUIDE)
# TAB 16: EXPORT
with tabs[16]:
    st.header("📥 Export & Code")
    
    st.subheader("📦 Export Data")
    
    # Create export format columns
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        # CSV Export
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📄 Download CSV",
            csv,
            "clean_data.csv",
            "text/csv",
            use_container_width=True
        )
    
    with col2:
        # Parquet Export
        try:
            parquet_data = export_utils.export_parquet(df)
            st.download_button(
                "📦 Download Parquet",
                parquet_data,
                "clean_data.parquet",
                "application/octet-stream",
                use_container_width=True,
                help="Efficient binary format, smaller file size"
            )
        except Exception as e:
            st.error(f"Parquet export error: {e}")
    
    with col3:
        # Excel Export with multiple sheets
        try:
            if st.session_state.data_profile:
                excel_data = export_utils.export_excel_with_sheets(
                    df,
                    st.session_state.data_profile,
                    st.session_state.logger.get_logs_raw()
                )
                st.download_button(
                    "📊 Download Excel",
                    excel_data,
                    "clean_data_report.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                    help="Multi-sheet workbook with data, profile, and operations"
                )
            else:
                st.info("Generate profile first for Excel export")
        except Exception as e:
            st.error(f"Excel export error: {e}")
    
    with col4:
        # Metadata JSON Export
        if st.session_state.data_profile:
            metadata_json = export_utils.export_metadata(
                st.session_state.data_profile,
                st.session_state.validator.export_schema() if st.session_state.validator.schema else None,
                st.session_state.logger.get_logs_raw(),
                {
                    'rows': len(df),
                    'columns': len(df.columns),
                    'file_name': st.session_state.current_file
                }
            )
            st.download_button(
                "📋 Download Metadata",
                metadata_json,
                "metadata.json",
                "application/json",
                use_container_width=True,
                help="Complete metadata for reproducibility"
            )
        else:
            st.info("Generate profile first for metadata")
    
    # Schema Export
    if st.session_state.validator.schema:
        st.subheader("🔐 Export Schema")
        schema_json = export_utils.export_schema_json(st.session_state.validator.export_schema())
        st.download_button(
            "💾 Download Schema JSON",
            schema_json,
            "data_schema.json",
            "application/json",
            help="Validation schema for future datasets"
        )
    
    # Python Code Export
    st.subheader("🐍 Python Pipeline Code")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        include_profiling = st.checkbox("Include profiling code", value=True)
    with col2:
        code_type = st.selectbox("Code style:", ["Enhanced", "Original"], key='code_style')
    
    if code_type == "Enhanced":
        py_code = export_utils.generate_enhanced_python_code(
            st.session_state.logger.get_logs_raw(),
            st.session_state.current_file,
            include_profiling=include_profiling
        )
    else:
        py_code = generate_pipeline_code(
            st.session_state.logger.get_logs_raw(),
            st.session_state.current_file
        )
    
    st.download_button(
        "🐍 Download Python Pipeline",
        py_code,
        "cleaning_pipeline.py",
        "text/x-python",
        use_container_width=True
    )
    
    st.subheader("📝 Pipeline Preview")
    st.code(py_code, language='python', line_numbers=True)

