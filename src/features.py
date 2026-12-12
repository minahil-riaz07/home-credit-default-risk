"""Phase 3: Feature engineering and preprocessing."""
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import TargetEncoder
from sklearn.pipeline import Pipeline


def engineer_features(X):
    """Create 5 domain-inspired ratio features. Guard against division by zero."""
    X = X.copy()
    
    # 1. CREDIT_INCOME_RATIO: credit amount per unit income (how much debt relative to income)
    X['CREDIT_INCOME_RATIO'] = np.where(
        X['AMT_INCOME_TOTAL'] > 0,
        X['AMT_CREDIT'] / X['AMT_INCOME_TOTAL'],
        0
    )
    
    # 2. ANNUITY_INCOME_RATIO: loan payment as % of income (affordability)
    X['ANNUITY_INCOME_RATIO'] = np.where(
        X['AMT_INCOME_TOTAL'] > 0,
        X['AMT_ANNUITY'] / X['AMT_INCOME_TOTAL'],
        0
    )
    
    # 3. CREDIT_TERM: loan duration in years (amortization length)
    X['CREDIT_TERM'] = np.where(
        X['AMT_ANNUITY'] > 0,
        X['AMT_CREDIT'] / X['AMT_ANNUITY'],
        0
    )
    
    # 4. EMPLOYED_AGE_RATIO: employment duration as fraction of age (career maturity)
    X['EMPLOYED_AGE_RATIO'] = np.where(
        X['AGE_YEARS'] > 0,
        X['EMPLOYED_YEARS'] / X['AGE_YEARS'],
        0
    )
    
    # 5. INCOME_PER_PERSON: income per family member (household purchasing power)
    X['INCOME_PER_PERSON'] = np.where(
        X['CNT_FAM_MEMBERS'] > 0,
        X['AMT_INCOME_TOTAL'] / X['CNT_FAM_MEMBERS'],
        0
    )
    
    return X


def build_preprocessor():
    """Build sklearn ColumnTransformer (unfitted).
    Will be fitted inside each Pipeline during CV.
    SK_ID_CURR and TARGET excluded from features."""
    
    # Define feature groups (will be identified during fit)
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
        ('scaler', RobustScaler())
    ])
    
    low_card_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    high_card_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('target_encoder', TargetEncoder(random_state=42))
    ])
    
    # Create preprocessor with column selector
    # Will identify numeric, low-card categorical, high-card categorical during fit
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, make_column_selector(dtype_include=['int64', 'float64'])),
            ('low_cat', low_card_transformer, make_column_selector_exclude_high_card()),
            ('high_cat', high_card_transformer, ['ORGANIZATION_TYPE', 'OCCUPATION_TYPE'])
        ],
        remainder='drop'
    )
    
    return preprocessor


def get_feature_groups(X):
    """Identify feature groups for the preprocessor."""
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    numeric_features = [c for c in numeric_features if c != 'SK_ID_CURR']  # Exclude identifier
    
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    
    high_card_cats = ['ORGANIZATION_TYPE', 'OCCUPATION_TYPE']
    high_card_cats = [c for c in high_card_cats if c in categorical_features]
    low_card_cats = [c for c in categorical_features if c not in high_card_cats]
    
    return numeric_features, low_card_cats, high_card_cats
