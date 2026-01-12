📊 Data Cleaning Pro - Educational Edition
Streamlit App
GitHub License
Python Version
Code Quality

Professional-grade data transformation and quality assurance platform with comprehensive profiling, validation, and ML readiness assessment.

🎯 Overview
Data Cleaning Pro is a powerful, open-source tool designed for data scientists, analysts, and engineers to:

✅ Profile data instantly - Understand distributions, types, and relationships
✅ Validate quality - Detect 12+ data quality issues automatically
✅ Score ML readiness - Assess if your data is production-ready
✅ Visualize insights - Interactive Plotly-powered dashboards
✅ Generate code - Export production-ready Python pipelines
✅ Export multiple formats - CSV, Parquet, Excel

Status: ✅ Live on Streamlit Cloud | 🔧 Production-ready | 📈 Actively maintained

🚀 Try It Live
Quick Start (2 minutes)
No installation required!

Go to: data-cleaning-pro.streamlit.app

Upload: CSV, Excel, or Parquet file

Explore: 10+ tabs with instant insights

Export: Download cleaned data + Python pipeline

Sample dataset included - Try the Titanic dataset immediately!

✨ Key Features
1️⃣ Overview Dashboard
Quick statistics (rows, columns, memory usage)

Data type breakdown (numeric, categorical, datetime)

Missing value summary

Duplicate detection

2️⃣ Comprehensive Profiling
Data type analysis

Missing value patterns

Statistical distributions (mean, median, std)

Correlation matrices (interactive heatmaps)

Unique value counts

3️⃣ Schema-Based Validation
12 automated quality checks:

Missing values detection

Duplicate row identification

Outlier detection (IQR method)

Inconsistent formatting

Data type violations

Negative value checks

String length analysis

Categorical consistency

Null percentage thresholds

And more!

4️⃣ ML Readiness Scoring
Automatic scoring (0-100%)

Feature analysis and recommendations

Missing value impact assessment

Feature scaling suggestions

Class imbalance detection (for classification)

Dimensionality analysis

5️⃣ Advanced Features
IDs & Types: Identify ID columns and infer relationships

Missing Data: Pattern analysis and missingness reasons

Outlier Detection: Visual and statistical methods

Transform Operations: One-hot encoding, scaling, binning

Discretization: Auto-bin continuous variables

Date/Time: Parse and analyze temporal data

Feature Engineering: Create derived features

Text Analysis: String-based feature detection

Duplicates: Find and handle duplicate records

Audit Trail: Track all transformations

6️⃣ Export & Code Generation
Data Formats: CSV, Parquet, Excel

Code Export: Complete Python pipeline

Metadata: Download data schema as JSON

Reproducibility: Generated code includes all transformations

7️⃣ Interactive Visualizations
Histograms, box plots, scatter plots

Correlation heatmaps

Missing value patterns

Distribution analysis

All powered by Plotly (interactive + exportable)

8️⃣ Comprehensive Guide
Built-in documentation

Best practices for data cleaning

Explanation of validation checks

ML readiness interpretation

📊 Real-World Use Cases
Data Science Teams:

Pre-ML data quality assessment

Feature engineering exploration

Data validation pipelines

Analytics Teams:

Data source quality monitoring

Business intelligence data prep

Report data validation

Students & Learners:

Understand data quality concepts

Practice data cleaning workflows

Learn Streamlit + data tools

Business Users:

Assess CSV data quality

Generate cleaning reports

Export validated datasets

🛠️ Tech Stack
Component	Technology	Purpose
Frontend	Streamlit 1.28+	Web interface
Data Processing	Pandas 2.0+	Data manipulation
Profiling	NumPy, Scikit-learn	Statistical analysis
Visualization	Plotly 5.0+	Interactive charts
Code Generation	Custom engine	Python pipeline export
Deployment	Streamlit Cloud	Live hosting
📋 Installation
Option 1: Cloud (Recommended)
No installation needed! Just visit: data-cleaning-pro.streamlit.app

Option 2: Local Development
Prerequisites: Python 3.8+

bash
# Clone repository
git clone https://github.com/zakariabenlahcen0/data-cleaning-pro.git
cd data-cleaning-pro

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run locally
streamlit run app.py
Runs at: http://localhost:8501

📦 Dependencies
text
streamlit==1.28.1
pandas==2.0.3
numpy==1.24.3
plotly==5.14.0
scikit-learn==1.3.0
openpyxl==3.1.2
See requirements.txt for complete list.

🎬 How to Use
Step 1: Upload Data
text
1. Click "Upload File" in sidebar
2. Select CSV, Excel, or Parquet file
3. Wait for instant analysis (< 5 seconds)
Step 2: Explore Tabs
text
📊 Overview       → High-level statistics
📈 Profiling      → Detailed distributions
✅ Validation     → Quality issues
🤖 ML Readiness   → ML score + recommendations
🎨 Visualizations → Interactive charts
⚙️ Advanced       → Feature engineering
📤 Export & Code  → Download & generate code
📚 Guide          → Documentation
Step 3: Take Action
text
• View quality issues
• Understand recommendations
• Generate cleaning code
• Export validated data
• Apply to your pipeline
📈 Example Workflow
Scenario: You have messy customer data with missing values and duplicates

python
# Step 1: Upload file in UI
# → Data Cleaning Pro detects 47 issues

# Step 2: Review validation results
# → 12% missing Age values
# → 3 duplicate customer records
# → Outliers in spending column

# Step 3: Generate Python pipeline
# → Copy code from "Export & Code" tab
# → Paste into your project

# Step 4: Apply transformations
import pandas as pd
from data_cleaning_pro import DataCleaner

df = pd.read_csv('customers.csv')
cleaner = DataCleaner(df)
df_clean = cleaner.fill_missing().remove_duplicates().handle_outliers()
df_clean.to_csv('customers_clean.csv', index=False)
📊 Sample Datasets
Built-in datasets available:

🚢 Titanic - Passenger data with missing values

🏠 House Prices - Real estate features

🌸 Iris - Classic classification dataset

Bring your own:

CSV files

Excel workbooks

Parquet files

🎯 Validation Checks Explained
Check	What It Detects	Example
Missing Values	Null/NaN counts	Age column: 19% missing
Duplicates	Exact row repeats	3 identical customer records
Outliers	Statistical anomalies	Salary = $999,999
Type Consistency	Mixed types in column	Age column: [25, "N/A", 30]
Format Issues	String patterns	Dates: [2023-01-01, 01/01/23]
Negative Values	Should be positive	Temperature = -500°C
String Length	Text field sizes	Email > 254 chars
Categories	Valid values	Status = "unknown"
Null Percentage	Missing thresholds	90% of column is null
ID Uniqueness	Should be unique	Duplicate user IDs
Numeric Bounds	Logical ranges	Age = 200 years old
Empty Columns	All nulls	Entire column is empty
🤖 ML Readiness Scoring
Score = 0-100%

Calculation:

✅ No missing values (+25)

✅ No duplicates (+20)

✅ Appropriate data types (+20)

✅ No outliers (+15)

✅ Balanced classes (+20)

Interpretation:

80-100%: Ready for ML training

60-79%: Minor cleaning needed

40-59%: Significant prep required

<40%: Requires major rework

Recommendations provided for each issue!

📚 Features Explained
Data Profiling
Analyzes every column to understand:

Type (numeric, categorical, text, datetime)

Distribution (histogram)

Central tendency (mean, median)

Spread (std, min, max)

Relationships (correlation)

Schema Validation
Runs rule-based checks to ensure:

Data matches expected types

Values within logical ranges

No unexpected nulls

No unwanted duplicates

Consistent formatting

ML Readiness
Assesses if data is ready for machine learning:

Sufficient samples

Minimal missing data

No extreme class imbalance

Appropriate feature types

No redundant features

🔧 Advanced Options
Feature Engineering
One-hot encoding for categories

Normalization/scaling

Feature binning

Date feature extraction

Data Transformations
String cleaning

Type conversion

Value replacement

Outlier handling

Export Options
Python pipeline code

Multiple file formats

Metadata/schema JSON

Full audit trail

📊 Performance
Dataset Size	Time to Analyze	Notes
1,000 rows	<1 second	Instant
10,000 rows	1-2 seconds	Very fast
100,000 rows	3-5 seconds	Standard
1M rows	10-15 seconds	Slower
10M+ rows	May exceed limits	Cloud constraints
Browser compatibility: Chrome, Firefox, Safari, Edge (latest versions)

🚀 Deployment
Option 1: Streamlit Cloud (Current)
✅ Live at: data-cleaning-pro.streamlit.app
✅ Auto-deploys from GitHub
✅ Free tier available
✅ 1GB RAM, 50MB storage

Option 2: Self-Hosted
bash
# Docker deployment
docker build -t data-cleaning-pro .
docker run -p 8501:8501 data-cleaning-pro

# Then access: http://localhost:8501
Option 3: Enterprise Deployment
Kubernetes support ready

Authentication integration available

Custom branding possible

Database connections supported

📝 File Structure
text
data-cleaning-pro/
├── app.py                 # Main Streamlit app
├── requirements.txt       # Dependencies
├── cleaning.py           # Core cleaning logic
├── profiling.py          # Profiling engine
├── validation.py         # Validation rules
├── visualization.py      # Plotly charts
├── code_generator.py     # Python export
├── export.py             # File export logic
├── docs_content.py       # Documentation
├── logger.py             # Logging utility
├── data/                 # Sample datasets
│   ├── hf_titanic.csv
│   └── ...
├── README.md             # This file
└── LICENSE               # MIT License
🤝 Contributing
We welcome contributions!

Fork the repository

Create a feature branch (git checkout -b feature/amazing-feature)

Commit changes (git commit -m 'Add amazing feature')

Push to branch (git push origin feature/amazing-feature)

Open a Pull Request

Ideas for contributions:

Additional validation rules

New visualization types

Performance optimizations

Documentation improvements

Language support

New export formats

📋 Roadmap
Current Version (1.0)
✅ Basic profiling
✅ Validation checks
✅ ML readiness
✅ Export functionality

Planned Features (1.1)
🔄 Database connections
🔄 Custom validation rules
🔄 Automated anomaly detection
🔄 Advanced feature engineering

Future (2.0)
💡 Collaborative workflows
💡 Real-time data monitoring
💡 API endpoints
💡 Mobile app

🐛 Known Issues & Limitations
Limitations:

Maximum file size: ~100MB (Streamlit Cloud)

Maximum rows: ~1M (performance)

No real-time streaming yet

Single-file processing (batch mode)

Reported Issues:

Large CSV parsing can be slow

Correlation heatmaps may be cluttered with >50 features

Excel files take slightly longer than CSV

Workarounds:

Use Parquet format (faster than CSV)

Filter columns before uploading

Use sampling for large datasets

Try local deployment for bigger data

📬 Support & Contact
Questions?

📧 Email: benlahcenzakaria0@gmail.com

💼 LinkedIn: zakariabenlahcen

🐙 GitHub Issues: Report a bug

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

TL;DR: Free to use, modify, and distribute with attribution.

🙏 Acknowledgments
Built with ❤️ by Zakaria Benlahcen
Data Science Master's Student | AI Enthusiast | Open Source Advocate

Special thanks to:

Streamlit team for amazing framework

Plotly for beautiful visualizations

Pandas for data processing excellence

Open source community for inspiration

📊 Project Stats
Language: Python 3.8+

Lines of Code: 650+

Core Modules: 10

Validation Rules: 12+

Export Formats: 3

GitHub Stars: ⭐ (Help us grow!)

Live Users: 🚀 (Checking now...)

🎓 Educational Value
Learn from this project:

Streamlit web app architecture

Data profiling algorithms

Validation rule design

Python code generation

Data visualization best practices

Production-grade Python code

Clean code principles

Perfect for:

Data science students

aspiring developers

Portfolio building

Interview preparation

Continuous learning

🚀 Getting Started in 3 Steps
1. Visit the App
Go to data-cleaning-pro.streamlit.app

2. Upload Data
CSV, Excel, or Parquet file (max 100MB)

3. Explore & Export
Click through 10 tabs, generate code, download cleaned data

That's it! No registration, no credit card, 100% free.

💡 Pro Tips
✅ Use Parquet format for faster uploads
✅ Start with small datasets to understand features
✅ Read the Guide tab for best practices
✅ Export Python code for your projects
✅ Share with colleagues for feedback
✅ Report issues to improve the app

📈 Next Steps After Cleaning
Apply transformations using generated code

Split into train/test sets

Train your ML model with confidence

Monitor quality in production

Iterate and improve with new data

Version: 1.0
Last Updated: January 2026
Status: ✅ Production Ready

🎯 TL;DR
Data Cleaning Pro is a free, open-source platform that helps you clean, validate, and prepare data for machine learning in minutes, not hours.

Try it now →

<div align="center">
Made with ❤️ in Casablanca, Morocco

⭐ If this helped you, please star this repository!

GitHub • Live App • LinkedIn • Email

</div>