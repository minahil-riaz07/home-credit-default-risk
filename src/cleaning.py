"""Phase 1: Data loading, cleaning, splitting. Plain functions."""
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import chi2_contingency
from config import RANDOM_STATE, DATA_DIR, REPORTS_DIR, MISSING_VALUE_THRESHOLD_PCT, WINSORIZE_PERCENTILES


def load_data():
    """Load train and test CSV files."""
    root = Path(__file__).resolve().parent.parent
    data_dir = root / DATA_DIR
    if not (data_dir / 'application_train.csv').exists():
        data_dir = root / '.kiro' / 'home-credit-default-risk'
    train_path = data_dir / 'application_train.csv'
    test_path = data_dir / 'application_test.csv'
    
    print(f"Loading {train_path}...")
    X_train_full = pd.read_csv(train_path)
    y_train = X_train_full['TARGET']
    X_train_full = X_train_full.drop('TARGET', axis=1)
    X_test = pd.read_csv(test_path)
    
    print(f"Train: {X_train_full.shape}, Test: {X_test.shape}")
    return X_train_full, y_train, X_test


def split_data(X, y):
    """Stratified 70/15/15 split (Train / Val / Test)."""
    from sklearn.model_selection import train_test_split
    
    # First: 70% train, 30% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )
    
    # Then: split temp 50/50 into val and test (each = 15% of original)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )
    
    return X_train, y_train, X_val, y_val, X_test, y_test


def analyze_missing(X_train, y_train):
    """Classify missing values: Structural / MAR / MCAR / No Missing.
    Returns DataFrame with classifications and p-values."""
    
    results = []
    
    for col in X_train.columns:
        n_missing = X_train[col].isna().sum()
        pct_missing = 100 * n_missing / len(X_train)
        
        classification = 'No Missing'
        p_value = np.nan
        effect_size = np.nan
        default_rate_missing = np.nan
        default_rate_present = np.nan
        structural_evidence = ''
        
        if n_missing == 0:
            classification = 'No Missing'
        else:
            # Check if structural: missing value cannot logically exist
            is_structural = False
            
            # OWN_CAR_AGE when no car (FLAG_OWN_CAR = N)
            if col == 'OWN_CAR_AGE' and 'FLAG_OWN_CAR' in X_train.columns:
                ct = pd.crosstab(X_train['FLAG_OWN_CAR'], X_train[col].isna(), margins=False)
                if 'N' in ct.index and True in ct.columns:
                    has_no_car = ct.loc['N', True]
                    has_no_car_and_age = ct.loc['N', False] if False in ct.columns else 0
                    # If everyone without a car has missing OWN_CAR_AGE, it's structural
                    if has_no_car > 0 and has_no_car_and_age == 0:
                        is_structural = True
                        structural_evidence = 'OWN_CAR_AGE missing when FLAG_OWN_CAR=N (crosstab verified)'
            
            # OCCUPATION_TYPE: Pensioners have no occupation (partly structural)
            if col == 'OCCUPATION_TYPE' and 'NAME_INCOME_TYPE' in X_train.columns:
                ct = pd.crosstab(X_train['NAME_INCOME_TYPE'], X_train[col].isna(), margins=False)
                if 'Pensioner' in ct.index and True in ct.columns:
                    pensioner_missing = ct.loc['Pensioner', True]
                    pensioner_present = ct.loc['Pensioner', False] if False in ct.columns else 0
                    # If Pensioners have missing OCCUPATION, it's partly structural
                    if pensioner_missing > pensioner_present:
                        structural_evidence = f'OCCUPATION_TYPE: {pensioner_missing:,} Pensioners missing (partly structural)'
            
            if is_structural:
                classification = 'Structural'
            else:
                # Test if MAR: p < 0.05 AND default-rate gap >= 1 percentage point
                has_missing = X_train[col].isna().astype(int)
                
                if has_missing.sum() > 0 and (has_missing == 0).sum() > 0:
                    # Create contingency table
                    ct = pd.crosstab(has_missing, y_train)
                    chi2, p_val, dof, expected = chi2_contingency(ct)
                    p_value = p_val
                    
                    default_rate_missing = y_train[has_missing == 1].mean()
                    default_rate_present = y_train[has_missing == 0].mean()
                    gap = abs(default_rate_missing - default_rate_present)
                    
                    # Calculate Cramer's V as effect size
                    n = len(X_train)
                    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
                    if min_dim > 0:
                        effect_size = np.sqrt(chi2 / (n * min_dim))
                    
                    # MAR: p < 0.05 AND gap >= 1pp
                    if p_val < 0.05 and gap >= 0.01:
                        classification = 'MAR'
                    else:
                        classification = 'MCAR'
        
        results.append({
            'Column': col,
            'Missing_Count': n_missing,
            'Missing_Pct': pct_missing,
            'Classification': classification,
            'P_Value': p_value,
            'Effect_Size_CramersV': effect_size,
            'Default_Rate_Missing': default_rate_missing,
            'Default_Rate_Present': default_rate_present,
            'Structural_Evidence': structural_evidence
        })
    
    df_analysis = pd.DataFrame(results).sort_values('Missing_Pct', ascending=False)
    return df_analysis


def drop_missing_cols(X_train, X_val, X_test, threshold_pct=MISSING_VALUE_THRESHOLD_PCT):
    """Drop columns with >= threshold% missing, except EXT_SOURCE_1/2/3.
    Apply same drops to all 3 sets. Return drop list."""
    
    # Identify columns to drop (computed on Train)
    missing_pct = X_train.isna().sum() / len(X_train) * 100
    drop_cols = missing_pct[missing_pct >= threshold_pct].index.tolist()
    
    # Keep EXT_SOURCE
    drop_cols = [c for c in drop_cols if 'EXT_SOURCE' not in c]
    
    print(f"Dropping {len(drop_cols)} columns with >= {threshold_pct}% missing")
    print(f"(except EXT_SOURCE_1/2/3 which are kept and imputed later)\n")
    
    if drop_cols:
        print("Columns dropped:")
        for col in sorted(drop_cols):
            pct = missing_pct[col]
            print(f"  - {col}: {pct:.1f}% missing")
    
    # Drop from all 3 sets
    X_train = X_train.drop(columns=drop_cols, errors='ignore')
    X_val = X_val.drop(columns=drop_cols, errors='ignore')
    X_test = X_test.drop(columns=drop_cols, errors='ignore')
    
    # Verify identical columns
    assert set(X_train.columns) == set(X_val.columns), "Train-Val columns mismatch"
    assert set(X_train.columns) == set(X_test.columns), "Train-Test columns mismatch"
    print(f"\nAll 3 sets have {len(X_train.columns)} identical columns (OK)")
    
    return X_train, X_val, X_test, drop_cols


def fix_days(X):
    """Fix DAYS_EMPLOYED anomaly, convert days to years."""
    X = X.copy()
    
    # DAYS_EMPLOYED = 365243 -> self-employed/pensioner
    if 'DAYS_EMPLOYED' in X.columns:
        X['DAYS_EMPLOYED_ANOM'] = (X['DAYS_EMPLOYED'] == 365243).astype(int)
        X.loc[X['DAYS_EMPLOYED'] == 365243, 'DAYS_EMPLOYED'] = np.nan
    
    # Convert to positive years/days
    if 'DAYS_BIRTH' in X.columns:
        X['AGE_YEARS'] = abs(X['DAYS_BIRTH']) / 365.25
    
    if 'DAYS_EMPLOYED' in X.columns:
        X['EMPLOYED_YEARS'] = abs(X['DAYS_EMPLOYED']) / 365.25
    
    if 'DAYS_ID_PUBLISH' in X.columns:
        X['DAYS_SINCE_ID_PUBLISH'] = abs(X['DAYS_ID_PUBLISH'])
    
    # Flag XNA gender
    if 'CODE_GENDER' in X.columns:
        X['FLAG_GENDER_XNA'] = (X['CODE_GENDER'] == 'XNA').astype(int)
    
    return X


def winsorize(X_train, X_val, X_test):
    """Winsorize AMT_INCOME_TOTAL and AMT_CREDIT at 1st/99th percentiles (limits from Train)."""
    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()
    
    for col in ['AMT_INCOME_TOTAL', 'AMT_CREDIT']:
        if col not in X_train.columns:
            continue
        
        lower = X_train[col].quantile(0.01)
        upper = X_train[col].quantile(0.99)
        
        X_train[col] = X_train[col].clip(lower, upper)
        X_val[col] = X_val[col].clip(lower, upper)
        X_test[col] = X_test[col].clip(lower, upper)
    
    return X_train, X_val, X_test
