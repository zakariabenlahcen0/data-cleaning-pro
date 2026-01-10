# Documentation Content - Educational Edition

DOCS_USER_GUIDE = """
### 🚀 Educational Guide: How to Master Data Cleaning

**1. Data Quality First**
   - Watch the **Quality Score** in the sidebar. It combines Completeness (filling missing values) and Uniqueness (removing duplicates).
   - Your goal is to get this score as high as possible without distorting the data's meaning.

**2. Learn by Doing**
   - Every tab has an **"ℹ️ Learn About..."** section. Open it!
   - It explains the *Why*, *How*, and *When* of each operation.
   - We provide **Real-World Examples** so you understand the business context.

**3. Visual Feedback**
   - Don't just click "Apply". Look at the **Before vs. After** comparison.
   - Did removing outliers change the dataset size too much?
   - Did log transformation compress the values as expected?

**4. The Audit Trail**
   - Check the **Audit Log** to trace your steps. This is crucial for "Reproducible Data Science".
"""

DOCS_TROUBLESHOOTING = """
### ❓ FAQ & Common Pitfalls

**Q: My Quality Score went down after removing rows!**
A: That's expected sometimes. "Completeness" might drop if you delete rows, but "Uniqueness" might rise. Quality is a balance.

**Q: I can't select columns for Feature Engineering.**
A: Ensure your columns are numeric. Use the **Type Conversion** tab if numbers are stored as text (Objects).

**Q: The "MICE" Imputation is very slow.**
A: MICE (Multivariate Imputation by Chained Equations) builds a model for *every* column. For large datasets (>10k rows), use **Mean** or **Median** for speed.
"""

DOCS_METHODS = {}

# RICH EDUCATIONAL DOCUMENTATION
DOCUMENTATION = {
    "Transform": {
        "description": "Alter the scale or distribution of data to satisfy model assumptions (e.g., Normality).",
        "icon": "⚡",
        "when_best_for": "Skewed data, outliers, or heteroscedasticity (varying variance).",
        "operations": {
            "Log Transform": {
                "description": "Applies the natural logarithm to compress the range of the data.",
                "formula": "y = log1p(x) = log(x + 1) (Handles zeros)",
                "when_to_use": "Right-skewed distributions (e.g., Income, Revenue, Population).",
                "real_world_examples": [
                    "💰 **Income Data**: Salaries range from $10k to $10M. Log transform compresses this to a 4-7 scale, making patterns visible.",
                    "🦠 **Viral Load**: Infection counts grow exponentially. Log scale allows linear tracking.",
                    "📈 **Stock Prices**: Analyzing percentage changes rather than absolute dollar changes."
                ],
                "pros": ["Significantly reduces skewness", "Compresses order-of-magnitude differences", "Stabilizes variance"],
                "cons": ["Cannot handle negative values", "Interpretation becomes multiplicative (e.g., '10% increase')", "Reversing (exp) required for predictions"]
            },
            "Power Transform": {
                "description": "Applies Yeo-Johnson transformation to make data resemble a Gaussian (Normal) distribution.",
                "formula": "Yeo-Johnson (Piecewise power function)",
                "when_to_use": "When you need to fix both skewness and heteroscedasticity, especially with negative values.",
                "real_world_examples": [
                    "📉 **Sensor Data**: Readings that drift negatively or positively.",
                    "🌡️ **Temperature Anomalies**: Deviations from average which can be positive or negative."
                ],
                "pros": ["Works with positive AND negative numbers", "Optimally searches for the best 'lambda' parameter", "Powerful normalization"],
                "cons": ["Computationally expensive (slow on big data)", "Complex mathematical interpretation"]
            },
            "Quantile Transform": {
                "description": "Non-parametrically maps data to a Uniform or Normal distribution based on rank.",
                "formula": "G^-1(F(x)) (Cumulative distribution mapping)",
                "when_to_use": "When the absolute magnitude doesn't matter, only the relative order (rank).",
                "real_world_examples": [
                    "🎨 **Image Processing**: Histogram equalization to improve contrast.",
                    "🎮 **Elo Ratings**: Forcing player rankings into a standard distribution."
                ],
                "pros": ["Robust to outliers (they just become the min/max)", "Enforces a specific distribution shape"],
                "cons": ["Destroys linear correlations", "Distorts the 'distance' between values"]
            },
            "Sqrt Transform": {
                "description": "Applies the square root.",
                "formula": "y = sqrt(x)",
                "when_to_use": "Count data or right-skewed data that is cleaner than log-worthy data.",
                "real_world_examples": [
                    "🛒 **Sales Counts**: Number of items sold per day (Poisson distribution).",
                    "🌧️ **Rainfall**: Daily precipitation data."
                ],
                "pros": ["Simple to interpret", "Handling zeros natively", "Less aggressive than Log"],
                "cons": ["Cannot handle negatives", "Weaker normalization power"]
            }
        }
    },
    "Discretize": {
        "description": "Convert continuous numbers into discrete buckets (bins) or categories.",
        "icon": "📦",
        "when_best_for": "Simplifying complex continuous relationships, conducting cohort analysis.",
        "operations": {
            "Equal Width": {
                "description": "Divides the range of data into N bins of the same size.",
                "formula": "Width = (Max - Min) / N",
                "when_to_use": "When the scale/units of the variable explain the grouping inherently.",
                "real_world_examples": [
                    "🎂 **Age Groups**: 0-10, 10-20, 20-30 etc.",
                    "🕒 **Time Slots**: 00:00-01:00, 01:00-02:00."
                ],
                "pros": ["Preserves the spread of the data", "Easy to explain"],
                "cons": ["Outliers can squash all data into one bin", "May create empty bins"]
            },
            "Equal Frequency": {
                "description": "Divides data so each bin has the same *count* of records (Percentiles).",
                "formula": "Percentiles: 0-20%, 20-40%, etc.",
                "when_to_use": "Skewed data where you want fair representation in each group.",
                "real_world_examples": [
                    "📊 **Test Scores**: Top 10% (A), Next 10% (B).",
                    "💸 **Customer Segments**: 'Low Spenders' (bottom 33%), 'Mid' (33%), 'VIP' (top 33%)."
                ],
                "pros": ["Handles skew well", "Ensures no empty bins", "Robust to outliers"],
                "cons": ["Bin widths vary (e.g., 'Low' might be $0-$100, 'High' $10k-$1M)"]
            },
            "Binarize": {
                "description": "Converts numerical values into 0 or 1 based on a threshold.",
                "formula": "x >= T ? 1 : 0",
                "when_to_use": "Creating boolean flags or simple segments.",
                "real_world_examples": [
                    "🔞 **Adult Status**: Age >= 18 -> 1 (Adult), 0 (Minor).",
                    "✅ **Pass/Fail**: Score >= 50 -> 1 (Pass)."
                ],
                "pros": ["Extremely simple", "Interpretable"],
                "cons": ["Massive loss of information"]
            }
        }
    },
    "Date/Time": {
        "description": "Extract signals from temporal data.",
        "icon": "📅",
        "when_best_for": "Time series analysis, seasonality, trend detection.",
        "operations": {
            "Parse DateTime": {
                "description": "Converts text strings into Python DateTime objects.",
                "formula": "pd.to_datetime()",
                "when_to_use": "Immediately after loading CSVs if dates are currently Strings.",
                "real_world_examples": [
                    "📋 **Log Files**: '2023-Oct-01 12:00' -> Timestamp.",
                    "🏥 **Patient Admission**: '01/05/2023' -> Date object."
                ],
                "pros": ["Enables time-math (A - B)", "Allows plotting time series"],
                "cons": ["Ambiguous formats (Day/Month order) can fail"]
            },
            "Extract Features": {
                "description": "Breaks a timestamp into its components (Year, Month, Day, DayOfWeek).",
                "formula": "dt.month, dt.dayofweek...",
                "when_to_use": "Machine Learning models usually cannot read a raw Date; they need 'Month' (1-12) or 'DayOfWeek' (0-6).",
                "real_world_examples": [
                    "🛍️ **Retail**: Is it a Weekend? (DayOfWeek >= 5).",
                    "🎄 **Seasonality**: Is it December? (Month == 12)."
                ],
                "pros": ["Reveals cyclical patterns", "Numeric input for models"],
                "cons": ["Increases column count"]
            }
        }
    },
    "Feat Eng": {
        "description": "Create new synthetic features to capture complex relationships.",
        "icon": "🔬",
        "when_best_for": "Improving model accuracy by exposing non-linear patterns.",
        "operations": {
            "Interaction": {
                "description": "Multiplies two numerical features together.",
                "formula": "Z = X * Y",
                "when_to_use": "When the effect of one variable depends on the level of another (Synergy).",
                "real_world_examples": [
                    "🏠 **Real Estate**: Length * Width = Area (Better predictor than L or W alone).",
                    "🚗 **Physics**: Mass * Acceleration = Force."
                ],
                "pros": ["Captures combined effects", "Simple to compute"],
                "cons": ["Multicollinearity (correlated with originals)", "Harder to interpret individual impact"]
            },
            "Polynomial": {
                "description": "Creates power terms (square, cubic) of a variable.",
                "formula": "x^2, x^3",
                "when_to_use": "When the relationship is curved (e.g. U-shaped or exponential).",
                "real_world_examples": [
                    "🛑 **Braking Distance**: Proportional to Speed Squared (Speed^2).",
                    "📉 **Diminishing Returns**: Productivity vs Hours Worked."
                ],
                "pros": ["Allows linear models to fit curves", "Captures acceleration/decay"],
                "cons": ["Sensitive to outliers (squares make them huge)", "Overfitting risk"]
            }
        }
    },
    "Text": {
        "description": "Clean unstructured text fields for consistency.",
        "icon": "✂️",
        "when_best_for": "NLP preparation, categorical unification.",
        "operations": {
            "Clean Text": {
                "description": "Standardizes text by Lowercasing, Stripping Whitespace, and removing Special Characters.",
                "formula": "text.lower().strip().replace(regex)",
                "when_to_use": "User input fields, comments, categories entered manually.",
                "real_world_examples": [
                    "📧 **Emails**: '  User@Example.COM ' -> 'user@example.com'.",
                    "🏷️ **Tags**: '#Python!!!' -> 'python'."
                ],
                "pros": ["Fixes duplicate categories ('Apple' vs 'apple')", "Reduces noise"],
                "cons": ["May lose semantic meaning (e.g. 'WHO' org vs 'who' pronoun)"]
            }
        }
    },
    "Duplicates": {
        "description": "Remove repeating rows to ensure data integrity.",
        "icon": "🧹",
        "when_best_for": "Cleaning data from join errors or re-uploads.",
        "operations": {
            "Remove Duplicates": {
                "description": "Identifies and removes rows where every value matches another row.",
                "formula": "df.drop_duplicates()",
                "when_to_use": "Almost always, unless duplicates are meaningful (e.g. two identical transactions).",
                "real_world_examples": [
                    "👥 **CRM**: Merging two client lists resulted in double entries.",
                    "💾 **Logs**: Server error caused double-writing of events."
                ],
                "pros": ["Prevents statistical bias", "Reduces dataset size"],
                "cons": ["Risk of removing valid identical events (rare)"]
            }
        }
    }
}
