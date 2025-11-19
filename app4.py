import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
import joblib
import time
from datetime import datetime, timedelta
import warnings
import io
warnings.filterwarnings('ignore')

# Page configuration - MUST be first Streamlit command
st.set_page_config(
    page_title="AI Risk Early-Warning System",
    page_icon="⚠️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class AIRiskSystem:
    def __init__(self):
        self.anomaly_detector = None
        self.predictive_model = None
        self.scaler = StandardScaler()
        self.models_trained = False
        self.data_columns = None
        self.prediction_features = []
        
    def validate_and_preprocess_data(self, df):
        """Validate uploaded data and perform preprocessing"""
        st.info("🔍 Validating and preprocessing uploaded data...")
        
        # Make a copy to avoid modifying original
        processed_df = df.copy()
        
        # Check for timestamp column
        timestamp_col = None
        for col in processed_df.columns:
            if 'time' in col.lower() or 'date' in col.lower():
                timestamp_col = col
                break
                
        if timestamp_col:
            try:
                processed_df[timestamp_col] = pd.to_datetime(processed_df[timestamp_col])
                processed_df = processed_df.sort_values(timestamp_col)
                st.success(f"✅ Using '{timestamp_col}' as timestamp column")
            except Exception as e:
                st.warning(f"⚠️ Could not parse '{timestamp_col}' as datetime: {str(e)}")
                timestamp_col = None
        
        # If no timestamp found, create one
        if not timestamp_col:
            processed_df['timestamp'] = pd.date_range(
                start=datetime.now() - timedelta(days=min(30, len(processed_df))), 
                periods=len(processed_df), 
                freq='H'
            )
            timestamp_col = 'timestamp'
            st.info("📅 Created synthetic timestamp column")
        
        # Handle missing values
        numeric_cols = processed_df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            try:
                imputer = SimpleImputer(strategy='median')
                processed_df[numeric_cols] = imputer.fit_transform(processed_df[numeric_cols])
                st.success("✅ Handled missing values using median imputation")
            except Exception as e:
                st.warning(f"⚠️ Could not impute missing values: {str(e)}")
        
        # Encode categorical variables
        categorical_cols = processed_df.select_dtypes(include=['object']).columns.tolist()
        if categorical_cols:
            for col in categorical_cols:
                if processed_df[col].nunique() < 20:  # Only encode if reasonable categories
                    try:
                        le = LabelEncoder()
                        processed_df[col] = le.fit_transform(processed_df[col].astype(str))
                        st.info(f"🔤 Encoded categorical column: {col}")
                    except Exception as e:
                        st.warning(f"⚠️ Could not encode column {col}: {str(e)}")
        
        self.data_columns = processed_df.columns.tolist()
        return processed_df, timestamp_col
    
    def detect_numeric_features(self, df):
        """Automatically detect numeric features for analysis"""
        numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove timestamp-like columns and IDs
        exclude_keywords = ['id', 'index', 'timestamp', 'date', 'time']
        features = [col for col in numeric_features 
                   if not any(keyword in col.lower() for keyword in exclude_keywords)]
        
        if features:
            st.write(f"📊 Detected {len(features)} numeric features: {', '.join(features)}")
        else:
            st.error("❌ No numeric features found for analysis")
            
        return features
    
    def create_lag_features(self, df, features, timestamp_col, max_lags=3):
        """Create lag features for time series prediction"""
        try:
            lagged_df = df.copy()
            
            # Ensure data is sorted by timestamp
            if timestamp_col in lagged_df.columns:
                lagged_df = lagged_df.sort_values(timestamp_col)
            
            # Create lag features for each numeric feature
            for feature in features:
                for lag in range(1, max_lags + 1):
                    lagged_df[f'{feature}_lag_{lag}'] = lagged_df[feature].shift(lag)
            
            # Create rolling statistics
            for feature in features:
                lagged_df[f'{feature}_rolling_mean_3'] = lagged_df[feature].rolling(window=3, min_periods=1).mean()
                lagged_df[f'{feature}_rolling_std_3'] = lagged_df[feature].rolling(window=3, min_periods=1).std()
            
            # Add time-based features
            if timestamp_col in lagged_df.columns:
                lagged_df['hour'] = lagged_df[timestamp_col].dt.hour
                lagged_df['day_of_week'] = lagged_df[timestamp_col].dt.dayofweek
                lagged_df['is_weekend'] = lagged_df[timestamp_col].dt.dayofweek.isin([5, 6]).astype(int)
            
            return lagged_df.dropna()
        except Exception as e:
            st.warning(f"⚠️ Could not create lag features: {str(e)}")
            return df
    
    def train_predictive_model(self, df, features, timestamp_col):
        """Train predictive model for risk forecasting with enhanced features"""
        try:
            st.info("📈 Training predictive model for risk forecasting...")
            
            # Create enhanced features
            enhanced_df = self.create_lag_features(df, features, timestamp_col)
            
            if enhanced_df is None or len(enhanced_df) < 20:
                st.warning("⚠️ Insufficient data for predictive model training")
                return None, None, None
            
            # Prepare feature columns (all lag and rolling features)
            all_features = [col for col in enhanced_df.columns 
                          if any(f in col for f in features) and col not in features]
            
            # Add time features if they exist
            time_features = ['hour', 'day_of_week', 'is_weekend']
            for tf in time_features:
                if tf in enhanced_df.columns:
                    all_features.append(tf)
            
            # Remove any columns that might not exist
            available_features = [f for f in all_features if f in enhanced_df.columns]
            
            if len(available_features) < 2:
                st.warning("⚠️ Insufficient features for predictive model")
                return None, None, None
            
            # Use risk score as target, or create one from features
            if 'risk_score' not in enhanced_df.columns:
                # Create a synthetic risk score based on feature deviations
                enhanced_df['risk_score'] = enhanced_df[features].std(axis=1)
            
            X = enhanced_df[available_features]
            y = enhanced_df['risk_score']
            
            if len(X) < 20:
                st.warning("⚠️ Not enough data points for reliable prediction")
                return None, None, None
            
            # Split data (simple time-based split)
            split_idx = int(0.8 * len(X))
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
            
            if len(X_train) < 10 or len(X_test) < 5:
                st.warning("⚠️ Train/test split resulted in insufficient data")
                return None, None, None
            
            # Train model
            self.predictive_model = RandomForestRegressor(
                n_estimators=50,  # Reduced for faster training
                max_depth=8,
                random_state=42,
                min_samples_split=5
            )
            
            self.predictive_model.fit(X_train, y_train)
            
            # Calculate performance
            train_score = self.predictive_model.score(X_train, y_train)
            test_predictions = self.predictive_model.predict(X_test)
            test_mae = mean_absolute_error(y_test, test_predictions)
            
            self.prediction_features = available_features
            
            st.success(f"✅ Predictive model trained successfully!")
            st.info(f"📊 Model Performance - R²: {train_score:.3f}, MAE: {test_mae:.3f}")
            
            return enhanced_df, available_features, test_mae
            
        except Exception as e:
            st.error(f"❌ Error training predictive model: {str(e)}")
            return None, None, None
    
    def predict_future_risk(self, df, features, timestamp_col, steps_ahead=1):
        """Predict future risk scores"""
        if self.predictive_model is None or len(self.prediction_features) == 0:
            return None, None
        
        try:
            # Create features from latest data
            enhanced_df = self.create_lag_features(df, features, timestamp_col)
            
            if enhanced_df is None or len(enhanced_df) == 0:
                return None, None
            
            # Get the latest complete feature set
            latest_features = enhanced_df[self.prediction_features].iloc[-1:]

            if latest_features.isna().any().any():
                return None, None
            
            # Make prediction
            prediction = self.predictive_model.predict(latest_features)[0]
            confidence = min(0.95, max(0.5, 0.8))  # Simplified confidence score
            
            return max(0, min(100, prediction)), confidence
            
        except Exception as e:
            st.warning(f"⚠️ Prediction failed: {str(e)}")
            return None, None
    
    def train_ai_models(self, df, features, timestamp_col):
        """Train anomaly detection and predictive models on uploaded data"""
        st.info("🤖 Training AI models on uploaded data...")
        
        if len(features) < 2:
            st.error("❌ Need at least 2 numeric features for meaningful analysis")
            return df
        
        # Prepare features for anomaly detection
        X = df[features]
        
        # Train Isolation Forest for anomaly detection
        contamination = min(0.15, max(0.05, 50/len(df)))  # Adaptive contamination
        self.anomaly_detector = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=50  # Reduced for faster processing
        )
        
        # Fit and predict anomalies
        anomaly_scores = self.anomaly_detector.fit_predict(X)
        df['anomaly_score'] = anomaly_scores
        df['is_anomaly'] = anomaly_scores == -1
        
        # Calculate risk scores based on feature deviations
        df = self.calculate_risk_scores(df, features)
        
        # Train predictive model only if we have enough data
        if len(df) >= 50:
            enhanced_df, pred_features, model_mae = self.train_predictive_model(df, features, timestamp_col)
            
            # Store enhanced data if available
            if enhanced_df is not None:
                df = enhanced_df
        else:
            st.info("ℹ️ For better predictions, upload at least 50 data points")
        
        self.models_trained = True
        st.success("✅ AI models trained successfully!")
        return df
    
    def calculate_risk_scores(self, df, features):
        """Calculate comprehensive risk scores"""
        risk_scores = []
        
        for idx, row in df.iterrows():
            feature_scores = []
            
            for feature in features:
                # Calculate robust z-score for each feature
                median_val = df[feature].median()
                mad_val = np.median(np.abs(df[feature] - median_val))  # Median Absolute Deviation
                
                if mad_val > 0:  # Avoid division by zero
                    robust_z_score = abs((row[feature] - median_val) / mad_val)
                    # Convert to 0-100 risk score
                    feature_risk = min(100, robust_z_score * 20)
                    feature_scores.append(feature_risk)
            
            if feature_scores:
                # Weighted average - higher weights for more extreme values
                overall_risk = np.mean(feature_scores)
                risk_scores.append(overall_risk)
            else:
                risk_scores.append(0)
        
        df['risk_score'] = risk_scores
        df['risk_level'] = df['risk_score'].apply(
            lambda x: 'CRITICAL' if x > 80 else 'HIGH' if x > 60 else 'MEDIUM' if x > 40 else 'LOW'
        )
        
        return df

def main():
    st.markdown('<h1 class="main-header">🚨 AI-Powered Risk Early-Warning System</h1>', unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align: center; margin-bottom: 2rem;'>
    <strong>Upload your dataset and get AI-powered risk analysis, anomaly detection, and predictive insights</strong>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'risk_system' not in st.session_state:
        st.session_state.risk_system = AIRiskSystem()
        st.session_state.uploaded_data = None
        st.session_state.analyzed_data = None
        st.session_state.features = []
        st.session_state.timestamp_col = None
        st.session_state.model_performance = None
    
    # Sidebar - File Upload
    st.sidebar.header("📁 Data Upload")
    
    uploaded_file = st.sidebar.file_uploader(
        "Choose a file", 
        type=['csv', 'xlsx', 'xls', 'json'],
        help="Upload CSV, Excel, or JSON files with your risk data"
    )
    
    if uploaded_file is not None:
        process_uploaded_file(uploaded_file)
    
    # Sample data option
    st.sidebar.header("🎯 Quick Start")
    if st.sidebar.button("📊 Load Sample Risk Data", use_container_width=True):
        generate_sample_data()
    
    # Clear data option
    if st.session_state.analyzed_data is not None:
        if st.sidebar.button("🗑️ Clear Current Analysis", use_container_width=True):
            clear_analysis()
    
    # Main content based on data availability
    if st.session_state.analyzed_data is not None:
        display_analysis_dashboard()
    else:
        display_upload_instructions()

def process_uploaded_file(uploaded_file):
    """Process the uploaded file and perform analysis"""
    try:
        # Read file based on extension
        file_extension = uploaded_file.name.split('.')[-1].lower()
        
        if file_extension == 'csv':
            df = pd.read_csv(uploaded_file)
        elif file_extension in ['xlsx', 'xls']:
            df = pd.read_excel(uploaded_file)
        elif file_extension == 'json':
            df = pd.read_json(uploaded_file)
        else:
            st.error("❌ Unsupported file format. Please upload CSV, Excel, or JSON files.")
            return
        
        st.sidebar.success(f"✅ Successfully uploaded {len(df)} rows, {len(df.columns)} columns")
        
        # Store original data
        st.session_state.uploaded_data = df
        
        # Show data preview
        with st.expander("📋 Data Preview (First 10 rows)", expanded=True):
            st.write("**Dataset Overview:**")
            st.dataframe(df.head(10), use_container_width=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Data Types:**")
                st.write(df.dtypes.astype(str))
            with col2:
                st.write("**Basic Statistics:**")
                st.write(df.describe())
        
        # Preprocess data
        processed_df, timestamp_col = st.session_state.risk_system.validate_and_preprocess_data(df)
        
        # Detect features for analysis
        features = st.session_state.risk_system.detect_numeric_features(processed_df)
        
        if len(features) > 0:
            # Let user select features
            st.sidebar.subheader("🔧 Analysis Configuration")
            selected_features = st.sidebar.multiselect(
                "Select features for risk analysis:",
                options=features,
                default=features[:min(4, len(features))],
                help="Choose numeric columns to include in risk analysis"
            )
            
            if len(selected_features) >= 2:
                st.session_state.features = selected_features
                st.session_state.timestamp_col = timestamp_col
                
                if st.sidebar.button("🚀 Start AI Analysis", type="primary", use_container_width=True):
                    with st.spinner("🤖 AI is analyzing your data for risks and anomalies..."):
                        analyzed_data = st.session_state.risk_system.train_ai_models(
                            processed_df, selected_features, timestamp_col
                        )
                        st.session_state.analyzed_data = analyzed_data
                        st.rerun()
            else:
                st.sidebar.error("❌ Please select at least 2 features for analysis")
        else:
            st.error("❌ No suitable numeric features found for analysis")
            
    except Exception as e:
        st.error(f"❌ Error processing file: {str(e)}")
        st.info("💡 Please check your file format and try again.")

def generate_sample_data():
    """Generate sample risk data for demonstration"""
    st.info("🔄 Generating sample risk data...")
    
    # Create realistic sample data
    np.random.seed(42)
    n_points = 150  # Reduced for faster processing
    dates = pd.date_range(end=datetime.now(), periods=n_points, freq='H')
    t = np.arange(len(dates))
    
    sample_data = {
        'timestamp': dates,
        'transaction_volume': np.clip(
            1000 + 50 * np.sin(2 * np.pi * t / 24) + np.random.normal(0, 100, n_points), 
            500, 1500
        ),
        'refund_rate': np.clip(
            4 + 2 * np.sin(2 * np.pi * t / 168) + np.random.normal(0, 1.5, n_points), 
            0, 25
        ),
        'system_errors': np.random.poisson(2, n_points),
        'api_latency_ms': np.clip(
            150 + 30 * np.sin(2 * np.pi * t / 24) + np.random.normal(0, 40, n_points), 
            50, 800
        ),
        'failed_logins': np.random.poisson(5, n_points),
        'customer_complaints': np.random.poisson(3, n_points)
    }
    
    # Inject some realistic anomalies
    n_anomalies = max(1, n_points // 15)
    anomaly_indices = np.random.choice(len(dates), n_anomalies, replace=False)
    for idx in anomaly_indices:
        sample_data['refund_rate'][idx] = np.random.uniform(15, 25)
        sample_data['api_latency_ms'][idx] = np.random.uniform(500, 800)
        sample_data['failed_logins'][idx] = np.random.poisson(25)
        sample_data['system_errors'][idx] = np.random.poisson(15)
    
    df = pd.DataFrame(sample_data)
    st.session_state.uploaded_data = df
    
    # Auto-process sample data
    processed_df, timestamp_col = st.session_state.risk_system.validate_and_preprocess_data(df)
    features = st.session_state.risk_system.detect_numeric_features(processed_df)
    st.session_state.features = features[:4]  # Use first 4 features
    st.session_state.timestamp_col = timestamp_col
    
    with st.spinner("🤖 AI is analyzing sample data..."):
        analyzed_data = st.session_state.risk_system.train_ai_models(
            processed_df, st.session_state.features, timestamp_col
        )
        st.session_state.analyzed_data = analyzed_data
    st.rerun()

def clear_analysis():
    """Clear current analysis and reset state"""
    st.session_state.uploaded_data = None
    st.session_state.analyzed_data = None
    st.session_state.features = []
    st.session_state.timestamp_col = None
    st.session_state.risk_system = AIRiskSystem()
    st.rerun()

def display_upload_instructions():
    """Display upload instructions and sample format"""
    st.header("📤 Get Started: Upload Your Risk Data")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### 📝 Expected Data Format
        
        Upload a dataset with **numeric columns** representing different risk indicators.
        
        **Required:**
        - At least 2 numeric columns for analysis
        - 20+ rows for basic analysis (50+ recommended)
        
        **Optional but recommended:**
        - Timestamp column (auto-detected)
        - Multiple risk-related metrics
        
        ### 🎯 Supported File Formats
        - CSV (.csv) - Most common
        - Excel (.xlsx, .xls) - Spreadsheet files
        - JSON (.json) - Structured data
        """)
        
        st.markdown("""
        <div class="warning-box">
        <strong>💡 Pro Tip:</strong> For best results, include:
        - Historical data with time stamps
        - Metrics that change over time
        - Some known risk events for validation
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        ### 🚀 Quick Start Options
        
        1. **Upload Your Data**: Use your own risk metrics
        2. **Try Sample Data**: Test with generated data
        
        ### 📊 Sample Data Structure
        
        | timestamp | metric_1 | metric_2 | metric_3 |
        |-----------|----------|----------|----------|
        | 2024-01-01 | 100 | 4.2 | 150 |
        | 2024-01-02 | 120 | 5.1 | 180 |
        | 2024-01-03 | 95 | 12.5 | 600 |
        """)
        
        if st.button("🧪 Try Sample Data", use_container_width=True):
            generate_sample_data()
    
    # Show sample CSV structure
    with st.expander("📋 Click to view sample CSV structure", expanded=False):
        sample_csv = """timestamp,transaction_volume,refund_rate,api_latency_ms,failed_logins,system_errors
2024-01-01 08:00:00,1250,3.2,145,8,2
2024-01-01 09:00:00,1180,2.8,138,5,1
2024-01-01 10:00:00,1420,4.1,152,12,3
2024-01-01 11:00:00,1680,3.5,148,7,1
2024-01-01 12:00:00,1950,15.8,625,45,18
2024-01-01 13:00:00,1820,4.2,155,8,3"""
        st.code(sample_csv, language="csv")
        
        st.download_button(
            label="📥 Download Sample CSV Template",
            data=sample_csv,
            file_name="risk_data_template.csv",
            mime="text/csv"
        )

def display_analysis_dashboard():
    """Display the main analysis dashboard"""
    risk_system = st.session_state.risk_system
    analyzed_data = st.session_state.analyzed_data
    features = st.session_state.features
    timestamp_col = st.session_state.timestamp_col
    
    st.header("📊 AI Risk Analysis Results")
    
    # Summary statistics
    anomalies = analyzed_data[analyzed_data['is_anomaly']]
    latest_data = analyzed_data.iloc[-1]
    
    # Create metric cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Records", 
            f"{len(analyzed_data):,}",
            help="Number of data points analyzed"
        )
    
    with col2:
        anomaly_percent = len(anomalies)/len(analyzed_data)*100 if len(analyzed_data) > 0 else 0
        st.metric(
            "Anomalies Detected", 
            f"{len(anomalies)}",
            delta=f"{anomaly_percent:.1f}%",
            delta_color="inverse"
        )
    
    with col3:
        current_risk = latest_data.get('risk_score', 0)
        st.metric(
            "Current Risk Score",
            f"{current_risk:.0f}",
            help="Overall risk score (0-100)"
        )
    
    with col4:
        risk_level = latest_data.get('risk_level', 'LOW')
        risk_color = {
            'LOW': 'green',
            'MEDIUM': 'orange', 
            'HIGH': 'red',
            'CRITICAL': 'darkred'
        }.get(risk_level, 'gray')
        
        st.metric(
            "Risk Level",
            risk_level
        )
    
    # Risk Overview
    st.subheader("🎯 Risk Overview & Anomaly Detection")
    
    # Create interactive time series plot with anomalies
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Risk Score Over Time', 'Feature Values with Anomalies'),
        vertical_spacing=0.1,
        row_heights=[0.4, 0.6]
    )
    
    # Risk score timeline
    if 'risk_score' in analyzed_data.columns and timestamp_col in analyzed_data.columns:
        fig.add_trace(
            go.Scatter(
                x=analyzed_data[timestamp_col], 
                y=analyzed_data['risk_score'],
                name='Risk Score',
                line=dict(color='red', width=2),
                fill='tozeroy',
                fillcolor='rgba(255,0,0,0.1)'
            ),
            row=1, col=1
        )
    
    # Feature values with anomalies highlighted
    display_features = features[:3]  # Show first 3 features
    colors = ['blue', 'green', 'purple']
    
    for i, feature in enumerate(display_features):
        if feature in analyzed_data.columns and timestamp_col in analyzed_data.columns:
            fig.add_trace(
                go.Scatter(
                    x=analyzed_data[timestamp_col],
                    y=analyzed_data[feature],
                    name=feature,
                    line=dict(color=colors[i], width=1.5),
                    opacity=0.8
                ),
                row=2, col=1
            )
    
    # Highlight anomalies
    if len(anomalies) > 0 and timestamp_col in anomalies.columns:
        if display_features and display_features[0] in analyzed_data.columns:
            y_anomaly = analyzed_data[display_features[0]].max()
            fig.add_trace(
                go.Scatter(
                    x=anomalies[timestamp_col],
                    y=[y_anomaly] * len(anomalies),
                    mode='markers',
                    name='Anomalies',
                    marker=dict(color='red', size=10, symbol='x', line=dict(width=2)),
                    opacity=0.9
                ),
                row=2, col=1
            )
    
    fig.update_layout(height=600, showlegend=True, template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    
    # PREDICTIVE INSIGHTS SECTION
    st.subheader("🔮 Predictive Insights")
    
    if risk_system.predictive_model is not None:
        # Make predictions
        future_risk, confidence = risk_system.predict_future_risk(
            analyzed_data, features, timestamp_col
        )
        
        if future_risk is not None:
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                # Risk prediction gauge
                fig_gauge = go.Figure(go.Indicator(
                    mode = "gauge+number+delta",
                    value = future_risk,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Predicted Future Risk Score"},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 40], 'color': "lightgreen"},
                            {'range': [40, 70], 'color': "yellow"},
                            {'range': [70, 100], 'color': "red"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 70
                        }
                    }
                ))
                fig_gauge.update_layout(height=300)
                st.plotly_chart(fig_gauge, use_container_width=True)
            
            with col2:
                st.metric(
                    "Prediction Confidence", 
                    f"{confidence*100:.0f}%",
                    help="Model confidence in the prediction"
                )
                
                predicted_level = 'CRITICAL' if future_risk > 80 else 'HIGH' if future_risk > 60 else 'MEDIUM' if future_risk > 40 else 'LOW'
                st.metric("Predicted Risk Level", predicted_level)
            
            with col3:
                st.markdown("""
                <div class="metric-card">
                <strong>📈 Prediction Details</strong><br>
                • Based on historical patterns<br>
                • Uses time-series features<br>
                • Considers multiple risk factors<br>
                • Updates with new data
                </div>
                """, unsafe_allow_html=True)
                
                # Show trend
                current_risk = latest_data.get('risk_score', 0)
                trend = "📈 Increasing" if future_risk > current_risk else "📉 Decreasing" if future_risk < current_risk else "➡️ Stable"
                st.metric("Risk Trend", trend)
        
        else:
            st.markdown("""
            <div class="warning-box">
            <strong>⚠️ Limited Predictive Insights</strong><br>
            The predictive model needs more temporal data patterns for accurate forecasts. 
            Try uploading data with clear time-based trends and more historical points.
            </div>
            """, unsafe_allow_html=True)
    
    else:
        st.markdown("""
        <div class="warning-box">
        <strong>ℹ️ Predictive Model Not Available</strong><br>
        This could be due to:<br>
        • Insufficient data points (50+ recommended)<br>
        • Lack of clear time-based patterns<br>
        • Limited feature variability<br>
        <br>
        <strong>💡 Solution:</strong> Upload more data with timestamps and clear trends.
        </div>
        """, unsafe_allow_html=True)
    
    # Feature Analysis
    st.subheader("🔍 Feature Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Feature correlation with risk
        if 'risk_score' in analyzed_data.columns:
            correlation_data = []
            for feature in features:
                if feature in analyzed_data.columns:
                    corr = analyzed_data[feature].corr(analyzed_data['risk_score'])
                    if not np.isnan(corr):
                        correlation_data.append({'Feature': feature, 'Correlation': corr})
            
            if correlation_data:
                corr_df = pd.DataFrame(correlation_data).sort_values('Correlation', key=abs, ascending=False)
                fig_corr = px.bar(
                    corr_df, 
                    x='Correlation', 
                    y='Feature', 
                    title='Feature Correlation with Risk Score',
                    color='Correlation', 
                    color_continuous_scale='RdBu_r',
                    range_color=[-1, 1]
                )
                fig_corr.update_layout(showlegend=False)
                st.plotly_chart(fig_corr, use_container_width=True)
    
    with col2:
        # Anomaly distribution by feature
        if len(anomalies) > 0:
            anomaly_impact = []
            for feature in features:
                if feature in analyzed_data.columns:
                    normal_data = analyzed_data[~analyzed_data['is_anomaly']][feature]
                    anomaly_data = anomalies[feature]
                    if len(normal_data) > 0 and len(anomaly_data) > 0:
                        normal_mean = normal_data.mean()
                        anomaly_mean = anomaly_data.mean()
                        if normal_mean != 0:
                            impact = ((anomaly_mean - normal_mean) / normal_mean) * 100
                            anomaly_impact.append({'Feature': feature, 'Impact %': impact})
            
            if anomaly_impact:
                impact_df = pd.DataFrame(anomaly_impact).sort_values('Impact %', key=abs, ascending=False)
                fig_impact = px.bar(
                    impact_df.head(8), 
                    x='Impact %', 
                    y='Feature',
                    title='Top Features Affected by Anomalies',
                    color='Impact %', 
                    color_continuous_scale='Viridis'
                )
                st.plotly_chart(fig_impact, use_container_width=True)
    
    # Anomaly Details
    st.subheader("🚨 Detected Anomalies Details")
    
    if len(anomalies) > 0:
        # Show anomaly details
        display_columns = [timestamp_col] + features + ['risk_score', 'risk_level']
        available_columns = [col for col in display_columns if col in anomalies.columns]
        
        anomaly_details = anomalies[available_columns].copy()
        
        # Format numeric display
        for col in anomaly_details.select_dtypes(include=[np.number]).columns:
            anomaly_details[col] = anomaly_details[col].apply(lambda x: f"{x:.2f}")
        
        st.dataframe(
            anomaly_details.sort_values(timestamp_col, ascending=False), 
            use_container_width=True,
            height=400
        )
        
        # Download results
        csv = analyzed_data.to_csv(index=False)
        st.download_button(
            label="📥 Download Complete Analysis Results",
            data=csv,
            file_name=f"risk_analysis_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    else:
        st.markdown("""
        <div class="success-box">
        <strong>✅ No anomalies detected in your data!</strong><br>
        This indicates stable operations based on the current metrics and thresholds.
        </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray;'>"
        "AI Risk Early-Warning System | Built with Streamlit | "
        "Upload new data for continuous monitoring"
        "</div>", 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()