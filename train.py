# ============================================================================
# REAL ESTATE PRICE PREDICTION - COMPLETE ERROR-FREE VERSION
# Dataset: House Price from Kaggle
# Big Data Essentials Project
# ============================================================================

# ============================================================================
# STEP 1: INSTALL AND IMPORT LIBRARIES
# ============================================================================

print("📦 Installing required libraries...")
import sys
import subprocess

# Install required packages
try:
    packages = ['seaborn', 'scikit-learn', 'joblib']
    for package in packages:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])
    print("✅ Packages installed!")
except:
    print("⚠️ Some packages may already be installed, continuing...")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.impute import SimpleImputer
from scipy import stats
import joblib
import warnings
import os
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 6)

print("✅ All libraries imported successfully!\n")

# ============================================================================
# STEP 2: DATASET SETUP
# ============================================================================

print("="*100)
print(" " * 25 + "REAL ESTATE PRICE PREDICTION PROJECT")
print(" " * 20 + "Unlocking the Secrets of Real Estate with Data")
print("="*100)

print("\n[STEP 1] DATASET SETUP")
print("="*100)
print("\n📋 Dataset Source: Kaggle House Price Dataset")
print("="*100)

# ============================================================================
# STEP 3: LOAD DATA
# ============================================================================

print("\n" + "="*100)
print("[STEP 2] LOADING DATA")
print("="*100)

# List all CSV files
all_files = os.listdir('.')
csv_files = [f for f in all_files if f.endswith('.csv')]

print(f"\n📁 Found {len(csv_files)} CSV file(s) in directory")

# Try to load dataset
df = None
dataset_name = None

# Try common house price dataset names
possible_names = ['House Price.csv', 'house_price.csv', 'HousePrice.csv', 
                  'house-price.csv', 'House Price India.csv']

for name in possible_names:
    if name in csv_files:
        try:
            df = pd.read_csv(name)
            dataset_name = name
            print(f"✅ Dataset loaded from '{name}'!")
            break
        except Exception as e:
            print(f"⚠️ Error loading {name}: {e}")

# If not found, create sample data
if df is None:
    print("\n" + "="*100)
    print("📌 Creating sample house price dataset for demonstration")
    print("="*100)
    
    # Create realistic sample dataset
    np.random.seed(42)
    n_samples = 500
    
    df = pd.DataFrame({
        'area': np.random.randint(500, 5000, n_samples),
        'bedrooms': np.random.randint(1, 6, n_samples),
        'bathrooms': np.random.randint(1, 4, n_samples),
        'stories': np.random.randint(1, 4, n_samples),
        'mainroad': np.random.choice(['yes', 'no'], n_samples),
        'guestroom': np.random.choice(['yes', 'no'], n_samples),
        'basement': np.random.choice(['yes', 'no'], n_samples),
        'hotwaterheating': np.random.choice(['yes', 'no'], n_samples),
        'airconditioning': np.random.choice(['yes', 'no'], n_samples),
        'parking': np.random.randint(0, 3, n_samples),
        'prefarea': np.random.choice(['yes', 'no'], n_samples),
        'furnishingstatus': np.random.choice(['furnished', 'semi-furnished', 'unfurnished'], n_samples)
    })
    
    # Generate realistic prices
    df['price'] = (
        df['area'] * 100 + 
        df['bedrooms'] * 50000 + 
        df['bathrooms'] * 30000 + 
        df['stories'] * 20000 +
        (df['airconditioning'] == 'yes') * 100000 +
        (df['basement'] == 'yes') * 80000 +
        (df['mainroad'] == 'yes') * 50000 +
        (df['prefarea'] == 'yes') * 70000 +
        df['parking'] * 25000 +
        np.random.normal(0, 50000, n_samples)
    )
    df['price'] = df['price'].abs()
    
    dataset_name = "Sample Dataset (Generated)"
    print("✅ Sample dataset created successfully!")

print(f"\n📊 Dataset: {dataset_name}")
print(f"📊 Dataset Shape: {df.shape}")
print(f"   • Rows: {df.shape[0]:,}")
print(f"   • Columns: {df.shape[1]}")

print("\n📌 First 10 rows:")
print(df.head(10))

print("\n📌 Dataset Information:")
df.info()

print("\n📌 Statistical Summary:")
print(df.describe())

# ============================================================================
# STEP 4: DATA QUALITY ANALYSIS
# ============================================================================

print("\n" + "="*100)
print("[STEP 3] DATA QUALITY ANALYSIS")
print("="*100)

print("\n📌 Missing Values Analysis:")
missing = df.isnull().sum()
if missing.sum() > 0:
    missing_df = pd.DataFrame({
        'Column': missing.index,
        'Missing_Count': missing.values,
        'Percentage': (missing.values / len(df)) * 100
    })
    missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)
    print(missing_df)
else:
    print("   ✅ No missing values found!")

# Identify target variable
print("\n🎯 Identifying Target Variable...")
price_columns = [col for col in df.columns if 'price' in col.lower()]

if price_columns:
    target_col = price_columns[0]
else:
    common_targets = ['SalePrice', 'price', 'Price', 'PRICE', 'sale_price', 'value']
    target_col = None
    for name in common_targets:
        if name in df.columns:
            target_col = name
            break
    if target_col is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        target_col = numeric_cols[-1] if len(numeric_cols) > 0 else df.columns[-1]

print(f"   ✅ Target Variable: '{target_col}'")
print(f"\n📊 Target Statistics:")
print(df[target_col].describe())
print(f"\n   • Mean: ${df[target_col].mean():,.2f}")
print(f"   • Median: ${df[target_col].median():,.2f}")
print(f"   • Skewness: {df[target_col].skew():.4f}")

# ============================================================================
# STEP 5: TARGET VARIABLE VISUALIZATION
# ============================================================================

print("\n" + "="*100)
print("[STEP 4] TARGET VARIABLE ANALYSIS")
print("="*100)

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('TARGET VARIABLE ANALYSIS - House Prices', fontsize=16, fontweight='bold')

axes[0, 0].hist(df[target_col], bins=50, color='#3498db', edgecolor='black', alpha=0.7)
axes[0, 0].set_xlabel('House Price ($)', fontsize=11)
axes[0, 0].set_ylabel('Frequency', fontsize=11)
axes[0, 0].set_title('Distribution of House Prices', fontweight='bold')
axes[0, 0].axvline(df[target_col].mean(), color='red', linestyle='--', label=f'Mean: ${df[target_col].mean():,.0f}')
axes[0, 0].axvline(df[target_col].median(), color='green', linestyle='--', label=f'Median: ${df[target_col].median():,.0f}')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

axes[0, 1].hist(np.log1p(df[target_col]), bins=50, color='#2ecc71', edgecolor='black', alpha=0.7)
axes[0, 1].set_xlabel('Log(House Price)', fontsize=11)
axes[0, 1].set_ylabel('Frequency', fontsize=11)
axes[0, 1].set_title('Log-Transformed Distribution', fontweight='bold')
axes[0, 1].grid(alpha=0.3)

bp = axes[1, 0].boxplot(df[target_col], vert=True, patch_artist=True,
                   boxprops=dict(facecolor='#e74c3c', alpha=0.7))
axes[1, 0].set_ylabel('House Price ($)', fontsize=11)
axes[1, 0].set_title('Boxplot - Outlier Detection', fontweight='bold')
axes[1, 0].grid(alpha=0.3)

stats.probplot(df[target_col], dist="norm", plot=axes[1, 1])
axes[1, 1].set_title('Q-Q Plot', fontweight='bold')
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

# ============================================================================
# STEP 6: CORRELATION ANALYSIS
# ============================================================================

print("\n" + "="*100)
print("[STEP 5] CORRELATION ANALYSIS")
print("="*100)

numeric_cols = df.select_dtypes(include=[np.number]).columns
print(f"\n📊 Number of numeric features: {len(numeric_cols)}")

if len(numeric_cols) > 1:
    correlation = df[numeric_cols].corr()
    
    plt.figure(figsize=(14, 10))
    sns.heatmap(correlation, annot=True, fmt='.2f', cmap='RdYlGn', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('CORRELATION HEATMAP', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.show()
    
    print(f"\n🔝 TOP 10 FEATURES CORRELATED WITH {target_col}:")
    print("="*100)
    target_corr = correlation[target_col].abs().sort_values(ascending=False)
    print(target_corr.head(11).to_string())
    
    # Bar chart of top features
    plt.figure(figsize=(12, 8))
    top_10 = target_corr.head(11)[1:]
    colors = ['green' if x > 0 else 'red' for x in correlation[target_col][top_10.index]]
    plt.barh(range(len(top_10)), correlation[target_col][top_10.index], color=colors, alpha=0.7)
    plt.yticks(range(len(top_10)), top_10.index)
    plt.xlabel('Correlation with Price', fontsize=12, fontweight='bold')
    plt.title('TOP 10 FEATURES - CORRELATION WITH PRICE', fontsize=14, fontweight='bold')
    plt.axvline(x=0, color='black', linewidth=0.8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

# ============================================================================
# STEP 7: FEATURE RELATIONSHIPS
# ============================================================================

print("\n" + "="*100)
print("[STEP 6] FEATURE RELATIONSHIPS")
print("="*100)

if len(numeric_cols) > 1:
    top_features = correlation[target_col].abs().sort_values(ascending=False).head(6).index.tolist()
    
    if len(top_features) > 2:
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('TOP FEATURES vs HOUSE PRICE', fontsize=16, fontweight='bold')
        
        for idx, feature in enumerate(top_features[1:6]):
            row, col = idx // 3, idx % 3
            axes[row, col].scatter(df[feature], df[target_col], alpha=0.5, s=30, color='#3498db')
            axes[row, col].set_xlabel(feature, fontsize=11, fontweight='bold')
            axes[row, col].set_ylabel('Price ($)', fontsize=11, fontweight='bold')
            corr_val = correlation.loc[feature, target_col]
            axes[row, col].set_title(f'{feature} vs Price (Corr: {corr_val:.3f})', fontweight='bold')
            
            # Add trend line
            try:
                valid_mask = ~(df[feature].isna() | df[target_col].isna())
                x_valid = df[feature][valid_mask].values
                y_valid = df[target_col][valid_mask].values
                
                if len(x_valid) > 1 and len(np.unique(x_valid)) > 1:
                    z = np.polyfit(x_valid, y_valid, 1)
                    p = np.poly1d(z)
                    axes[row, col].plot(df[feature], p(df[feature].fillna(0)), "r--", alpha=0.8, linewidth=2)
            except:
                pass
            
            axes[row, col].grid(alpha=0.3)
        
        if len(top_features) < 6:
            fig.delaxes(axes[1, 2])
        
        plt.tight_layout()
        plt.show()

# ============================================================================
# STEP 8: DATA PREPROCESSING
# ============================================================================

print("\n" + "="*100)
print("[STEP 7] DATA PREPROCESSING")
print("="*100)

df_processed = df.copy()

print("\n📌 Handling Missing Values...")
# Handle numeric columns
numeric_cols_proc = df_processed.select_dtypes(include=[np.number]).columns
for col in numeric_cols_proc:
    if df_processed[col].isnull().sum() > 0:
        median_val = df_processed[col].median()
        if pd.isna(median_val):
            median_val = 0
        df_processed[col].fillna(median_val, inplace=True)

# Handle categorical columns
categorical_cols = df_processed.select_dtypes(include=['object']).columns
for col in categorical_cols:
    if df_processed[col].isnull().sum() > 0:
        if len(df_processed[col].mode()) > 0:
            mode_val = df_processed[col].mode()[0]
        else:
            mode_val = 'Unknown'
        df_processed[col].fillna(mode_val, inplace=True)

print(f"✅ Missing values handled. Remaining: {df_processed.isnull().sum().sum()}")

print("\n📌 Encoding Categorical Variables...")
label_encoders = {}

for col in categorical_cols:
    if col != target_col:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col].astype(str))
        label_encoders[col] = le

print(f"✅ Encoded {len([c for c in categorical_cols if c != target_col])} categorical features")

print("\n📌 Outlier Analysis...")
Q1 = df_processed[target_col].quantile(0.25)
Q3 = df_processed[target_col].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers = df_processed[(df_processed[target_col] < lower_bound) | (df_processed[target_col] > upper_bound)]
print(f"   • Outliers detected: {len(outliers)} ({len(outliers)/len(df_processed)*100:.2f}%)")

# ============================================================================
# STEP 9: FEATURE ENGINEERING
# ============================================================================

print("\n" + "="*100)
print("[STEP 8] FEATURE ENGINEERING")
print("="*100)

initial_features = df_processed.shape[1]
created_features = []

# Create new features safely
if 'area' in df_processed.columns and target_col in df_processed.columns:
    df_processed['price_per_sqft'] = df_processed[target_col] / (df_processed['area'].replace(0, 1) + 1)
    created_features.append('price_per_sqft')

if 'bedrooms' in df_processed.columns and 'bathrooms' in df_processed.columns:
    df_processed['total_rooms'] = df_processed['bedrooms'] + df_processed['bathrooms']
    created_features.append('total_rooms')

year_cols = [col for col in df_processed.columns if 'year' in col.lower()]
if year_cols:
    for year_col in year_cols:
        if 'built' in year_col.lower():
            df_processed['house_age'] = 2024 - df_processed[year_col]
            created_features.append('house_age')
            break

if 'bedrooms' in df_processed.columns and 'stories' in df_processed.columns:
    df_processed['rooms_per_floor'] = df_processed['bedrooms'] / (df_processed['stories'].replace(0, 1) + 1)
    created_features.append('rooms_per_floor')

new_features = df_processed.shape[1] - initial_features
print(f"\n✅ Created {new_features} new features: {created_features}")

# Clean all NaN and infinite values
print("\n📌 Cleaning data after feature engineering...")
df_processed = df_processed.replace([np.inf, -np.inf], np.nan)

for col in df_processed.columns:
    if df_processed[col].isnull().sum() > 0:
        if df_processed[col].dtype in ['float64', 'int64']:
            median_val = df_processed[col].median()
            if pd.isna(median_val):
                median_val = 0
            df_processed[col].fillna(median_val, inplace=True)
        else:
            if len(df_processed[col].mode()) > 0:
                mode_val = df_processed[col].mode()[0]
            else:
                mode_val = 'Unknown'
            df_processed[col].fillna(mode_val, inplace=True)

print(f"✅ All NaN values handled. Total features: {df_processed.shape[1]}")
print(f"✅ Remaining NaN values: {df_processed.isnull().sum().sum()}")

# ============================================================================
# STEP 10: TRAIN-TEST SPLIT
# ============================================================================

print("\n" + "="*100)
print("[STEP 9] TRAIN-TEST SPLIT AND SCALING")
print("="*100)

# Separate features and target
X = df_processed.drop(columns=[target_col])
y = df_processed[target_col]

# Final cleanup
X = X.replace([np.inf, -np.inf], np.nan)
y = y.replace([np.inf, -np.inf], np.nan)

# Imputation
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)

if y.isnull().sum() > 0:
    y = y.fillna(y.median())

print(f"\n📊 Dataset Overview:")
print(f"   • Total samples: {len(X_imputed):,}")
print(f"   • Total features: {X_imputed.shape[1]}")
print(f"   • NaN in X: {X_imputed.isnull().sum().sum()}")
print(f"   • NaN in y: {y.isnull().sum()}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)

print(f"\n📊 Train-Test Split (80-20):")
print(f"   • Training: {X_train.shape[0]:,} samples")
print(f"   • Testing: {X_test.shape[0]:,} samples")

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Final safety check
X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0, posinf=0.0, neginf=0.0)
X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0, posinf=0.0, neginf=0.0)

print("\n✅ Features scaled using StandardScaler")
print("✅ Data is clean and ready for modeling!")

# ============================================================================
# STEP 11: MODEL TRAINING
# ============================================================================

print("\n" + "="*100)
print("[STEP 10] MODEL TRAINING AND EVALUATION")
print("="*100)

models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=10.0, random_state=42),
    'Lasso Regression': Lasso(alpha=1.0, random_state=42, max_iter=10000),
    'Decision Tree': DecisionTreeRegressor(max_depth=10, min_samples_split=20, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
}

results = []

print("\n📌 Training 6 models...\n")
print("-" * 100)

for name, model in models.items():
    print(f"🔄 Training {name}...", end=' ')
    
    try:
        model.fit(X_train_scaled, y_train)
        
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)
        
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        test_mape = np.mean(np.abs((y_test - y_pred_test) / (y_test + 1e-10))) * 100
        
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2', n_jobs=-1)
        
        results.append({
            'Model': name,
            'Train_RMSE': train_rmse,
            'Test_RMSE': test_rmse,
            'Train_R2': train_r2,
            'Test_R2': test_r2,
            'Test_MAE': test_mae,
            'Test_MAPE': test_mape,
            'CV_R2_Mean': cv_scores.mean(),
            'CV_R2_Std': cv_scores.std()
        })
        
        print(f"✅ Test R²: {test_r2:.4f} | RMSE: ${test_rmse:,.0f}")
    except Exception as e:
        print(f"❌ Error: {e}")

print("-" * 100)

results_df = pd.DataFrame(results).sort_values('Test_R2', ascending=False)

print("\n" + "="*100)
print("📊 MODEL PERFORMANCE COMPARISON")
print("="*100)
print(results_df.to_string())

best_model_name = results_df.iloc[0]['Model']
best_r2 = results_df.iloc[0]['Test_R2']
best_rmse = results_df.iloc[0]['Test_RMSE']
best_mae = results_df.iloc[0]['Test_MAE']
best_mape = results_df.iloc[0]['Test_MAPE']

print(f"\n🏆 BEST MODEL: {best_model_name}")
print("="*100)
print(f"   • Test R² Score: {best_r2:.4f}")
print(f"   • Test RMSE: ${best_rmse:,.2f}")
print(f"   • Test MAE: ${best_mae:,.2f}")
print(f"   • Test MAPE: {best_mape:.2f}%")
print("="*100)

# ============================================================================
# STEP 12: MODEL COMPARISON VISUALIZATION
# ============================================================================

print("\n" + "="*100)
print("[STEP 11] MODEL VISUALIZATION")
print("="*100)

fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('MODEL PERFORMANCE COMPARISON', fontsize=18, fontweight='bold')

axes[0, 0].barh(results_df['Model'], results_df['Test_R2'], color='#3498db', alpha=0.8)
axes[0, 0].set_xlabel('Test R² Score', fontsize=12, fontweight='bold')
axes[0, 0].set_title('R² Score (Higher is Better)', fontweight='bold')
axes[0, 0].invert_yaxis()
axes[0, 0].grid(alpha=0.3)

axes[0, 1].barh(results_df['Model'], results_df['Test_RMSE'], color='#e74c3c', alpha=0.8)
axes[0, 1].set_xlabel('Test RMSE ($)', fontsize=12, fontweight='bold')
axes[0, 1].set_title('RMSE (Lower is Better)', fontweight='bold')
axes[0, 1].invert_yaxis()
axes[0, 1].grid(alpha=0.3)

axes[0, 2].barh(results_df['Model'], results_df['Test_MAE'], color='#2ecc71', alpha=0.8)
axes[0, 2].set_xlabel('Test MAE ($)', fontsize=12, fontweight='bold')
axes[0, 2].set_title('MAE (Lower is Better)', fontweight='bold')
axes[0, 2].invert_yaxis()
axes[0, 2].grid(alpha=0.3)

x_pos = np.arange(len(results_df))
width = 0.35
axes[1, 0].bar(x_pos - width/2, results_df['Train_R2'], width, label='Train R²', color='#3498db', alpha=0.8)
axes[1, 0].bar(x_pos + width/2, results_df['Test_R2'], width, label='Test R²', color='#e74c3c', alpha=0.8)
axes[1, 0].set_xlabel('Model', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('R² Score', fontsize=12, fontweight='bold')
axes[1, 0].set_title('Overfitting Analysis', fontweight='bold')
axes[1, 0].set_xticks(x_pos)
axes[1, 0].set_xticklabels(results_df['Model'], rotation=45, ha='right')
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)

axes[1, 1].barh(results_df['Model'], results_df['Test_MAPE'], color='#9b59b6', alpha=0.8)
axes[1, 1].set_xlabel('MAPE (%)', fontsize=12, fontweight='bold')
axes[1, 1].set_title('Mean Absolute Percentage Error', fontweight='bold')
axes[1, 1].invert_yaxis()
axes[1, 1].grid(alpha=0.3)

axes[1, 2].bar(range(len(results_df)), results_df['CV_R2_Mean'], yerr=results_df['CV_R2_Std'], 
               color='#f39c12', alpha=0.7, error_kw={'elinewidth': 2, 'capsize': 5})
axes[1, 2].set_xlabel('Model', fontsize=12, fontweight='bold')
axes[1, 2].set_ylabel('CV R² Score', fontsize=12, fontweight='bold')
axes[1, 2].set_title('5-Fold Cross-Validation', fontweight='bold')
axes[1, 2].set_xticks(range(len(results_df)))
axes[1, 2].set_xticklabels(results_df['Model'], rotation=45, ha='right')
axes[1, 2].grid(alpha=0.3)

plt.tight_layout()
plt.show()

# ============================================================================
# STEP 13: PREDICTION ANALYSIS
# ============================================================================

print("\n" + "="*100)
print("[STEP 12] PREDICTION ANALYSIS")
print("="*100)

best_model = models[best_model_name]
best_model.fit(X_train_scaled, y_train)
y_pred_final = best_model.predict(X_test_scaled)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle(f'PREDICTION ANALYSIS - {best_model_name}', fontsize=16, fontweight='bold')

axes[0, 0].scatter(y_test, y_pred_final, alpha=0.6, s=50, color='#3498db', edgecolors='black', linewidth=0.5)
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=3, label='Perfect Prediction')
axes[0, 0].set_xlabel('Actual Price ($)', fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('Predicted Price ($)', fontsize=12, fontweight='bold')
axes[0, 0].set_title('Actual vs Predicted', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)
axes[0, 0].text(0.05, 0.95, f'R² = {best_r2:.4f}', transform=axes[0, 0].transAxes, 
                fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

residuals = y_test - y_pred_final
axes[0, 1].scatter(y_pred_final, residuals, alpha=0.6, s=50, color='#e74c3c', edgecolors='black', linewidth=0.5)
axes[0, 1].axhline(y=0, color='black', linestyle='--', linewidth=2)
axes[0, 1].set_xlabel('Predicted Price ($)', fontsize=12, fontweight='bold')
axes[0, 1].set_ylabel('Residuals ($)', fontsize=12, fontweight='bold')
axes[0, 1].set_title('Residual Plot', fontweight='bold')
axes[0, 1].grid(alpha=0.3)

axes[1, 0].hist(residuals, bins=50, color='#9b59b6', edgecolor='black', alpha=0.7)
axes[1, 0].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[1, 0].set_xlabel('Prediction Error ($)', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
axes[1, 0].set_title('Error Distribution', fontweight='bold')
axes[1, 0].grid(alpha=0.3)

sample_size = min(50, len(y_test))
indices = range(sample_size)
y_test_array = y_test.values if hasattr(y_test, 'values') else np.array(y_test)
axes[1, 1].plot(indices, y_test_array[:sample_size], 'o-', label='Actual', color='#2ecc71', linewidth=2, markersize=6)
axes[1, 1].plot(indices, y_pred_final[:sample_size], 's-', label='Predicted', color='#e74c3c', linewidth=2, markersize=6)
axes[1, 1].set_xlabel('Sample Index', fontsize=12, fontweight='bold')
axes[1, 1].set_ylabel('Price ($)', fontsize=12, fontweight='bold')
axes[1, 1].set_title(f'First {sample_size} Predictions', fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

# ============================================================================
# STEP 14: FEATURE IMPORTANCE
# ============================================================================

print("\n" + "="*100)
print("[STEP 13] FEATURE IMPORTANCE")
print("="*100)

if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print("\n🔝 TOP 15 MOST IMPORTANT FEATURES:")
    print("="*100)
    print(feature_importance.head(15).to_string())
    
    plt.figure(figsize=(12, 10))
    top_15 = feature_importance.head(15)
    colors = plt.cm.viridis(np.linspace(0, 1, len(top_15)))
    plt.barh(range(len(top_15)), top_15['Importance'], color=colors, alpha=0.8, edgecolor='black')
    plt.yticks(range(len(top_15)), top_15['Feature'])
    plt.xlabel('Importance Score', fontsize=13, fontweight='bold')
    plt.title('TOP 15 MOST IMPORTANT FEATURES', fontsize=14, fontweight='bold', pad=20)
    plt.gca().invert_yaxis()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
else:
    print("⚠️ Feature importance not available for this model type")
    if hasattr(best_model, 'coef_'):
        print("\n📊 Showing feature coefficients instead:")
        feature_coef = pd.DataFrame({
            'Feature': X.columns,
            'Coefficient': best_model.coef_
        }).sort_values('Coefficient', ascending=False, key=abs)
        print(feature_coef.head(15).to_string())

# ============================================================================
# STEP 15: SAVE RESULTS
# ============================================================================

print("\n" + "="*100)
print("[STEP 14] SAVING RESULTS")
print("="*100)

try:
    results_df.to_csv('model_comparison_results.csv', index=False)
    print("✅ Saved: model_comparison_results.csv")
    
    y_test_array = y_test.values if hasattr(y_test, 'values') else np.array(y_test)
    error_analysis = pd.DataFrame({
        'Actual_Price': y_test_array,
        'Predicted_Price': y_pred_final,
        'Error': y_test_array - y_pred_final,
        'Absolute_Error': np.abs(y_test_array - y_pred_final),
        'Percentage_Error': np.abs((y_test_array - y_pred_final) / (y_test_array + 1e-10)) * 100
    })
    error_analysis.to_csv('prediction_results.csv', index=False)
    print("✅ Saved: prediction_results.csv")
    
    joblib.dump(best_model, 'best_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(imputer, 'imputer.pkl')
    print("✅ Saved: best_model.pkl")
    print("✅ Saved: scaler.pkl")
    print("✅ Saved: imputer.pkl")
except Exception as e:
    print(f"⚠️ Error saving files: {e}")
    print("Files will be available in memory but not saved to disk")

# ============================================================================
# STEP 16: FINAL SUMMARY
# ============================================================================

print("\n" + "="*100)
print("📋 PROJECT SUMMARY")
print("="*100)

print(f"\n✅ Dataset: {dataset_name}")
print(f"✅ Total Samples: {df.shape[0]:,}")
print(f"✅ Total Features: {df.shape[1]}")
print(f"✅ Target Variable: {target_col}")
print(f"✅ Training Samples: {X_train.shape[0]:,}")
print(f"✅ Testing Samples: {X_test.shape[0]:,}")
print(f"✅ Features Used: {X.shape[1]}")
print(f"✅ Models Trained: {len(models)}")

print(f"\n🏆 BEST MODEL: {best_model_name}")
print("="*100)
print(f"   • Test R² Score: {best_r2:.4f} ({best_r2*100:.2f}% variance explained)")
print(f"   • Test RMSE: ${best_rmse:,.2f}")
print(f"   • Test MAE: ${best_mae:,.2f}")
print(f"   • Test MAPE: {best_mape:.2f}%")

print("\n📊 MODEL INTERPRETATION:")
if best_r2 >= 0.9:
    print("   🌟 Excellent! Model explains over 90% of price variance")
elif best_r2 >= 0.8:
    print("   ✅ Very Good! Model explains over 80% of price variance")
elif best_r2 >= 0.7:
    print("   👍 Good! Model explains over 70% of price variance")
else:
    print("   ⚠️ Moderate performance. Consider feature engineering or more data")

print("\n📁 Output Files Generated:")
print("   • model_comparison_results.csv - Performance metrics for all models")
print("   • prediction_results.csv - Detailed prediction analysis")
print("   • best_model.pkl - Trained model for future predictions")
print("   • scaler.pkl - Feature scaler for preprocessing")
print("   • imputer.pkl - Imputer for handling missing values")

print("\n" + "="*100)
print("✅ PROJECT COMPLETED SUCCESSFULLY!")
print("="*100)

# ============================================================================
# STEP 17: HOW TO USE THE MODEL
# ============================================================================

print("\n" + "="*100)
print("💡 HOW TO USE THE SAVED MODEL FOR NEW PREDICTIONS")
print("="*100)

print("""
To make predictions on new data, use the following code:

```python
import joblib
import pandas as pd
import numpy as np

# Load the saved model, scaler, and imputer
loaded_model = joblib.load('best_model.pkl')
loaded_scaler = joblib.load('scaler.pkl')
loaded_imputer = joblib.load('imputer.pkl')

# Create sample data (replace with your actual data)
# Make sure to include ALL features that were used during training
new_data = pd.DataFrame({
    'area': [2500],
    'bedrooms': [3],
    'bathrooms': [2],
    'stories': [2],
    'mainroad': [1],  # 1 for 'yes', 0 for 'no'
    'guestroom': [0],
    'basement': [1],
    'hotwaterheating': [0],
    'airconditioning': [1],
    'parking': [2],
    'prefarea': [1],
    'furnishingstatus': [2]  # 2='furnished', 1='semi-furnished', 0='unfurnished'
})

# Add engineered features (if they were created during training)
new_data['price_per_sqft'] = 0  # Will be calculated properly
new_data['total_rooms'] = new_data['bedrooms'] + new_data['bathrooms']
new_data['rooms_per_floor'] = new_data['bedrooms'] / (new_data['stories'] + 1)

# Preprocess: Impute missing values
new_data_imputed = loaded_imputer.transform(new_data)

# Scale the features
new_data_scaled = loaded_scaler.transform(new_data_imputed)

# Make prediction
predicted_price = loaded_model.predict(new_data_scaled)
print(f'Predicted House Price: ${predicted_price[0]:,.2f}')
```

IMPORTANT NOTES:
1. New data must have the SAME features as training data
2. Features must be in the SAME order
3. Categorical variables must be encoded the same way (yes=1, no=0)
4. Always impute and scale the data before prediction
5. Include engineered features if they were created during training

Available features in this model:
""")

print("\n📋 Features used in model:")
for i, col in enumerate(X.columns, 1):
    print(f"   {i}. {col}")

print("\n" + "="*100)
print("🎉 Thank you for using this Real Estate Price Prediction System!")
print("🎉 Your Big Data Essentials project is complete!")
print("="*100)

print("\n📚 Next Steps:")
print("   1. Write your project report using the results")
print("   2. Create presentation slides with the visualizations")
print("   3. Document your methodology and findings")
print("   4. Prepare for project demonstration")
print("\n" + "="*100)
