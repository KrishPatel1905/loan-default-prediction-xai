import os
import joblib
import numpy as np
import pandas as pd

# Path resolution for model artifact (supports running from any working directory)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
POSSIBLE_PATHS = [
    os.path.join(CURRENT_DIR, 'artifacts', 'model_data.joblib'),
    os.path.join(CURRENT_DIR, '..', 'artifacts', 'model_data.joblib'),
    'artifacts/model_data.joblib',
    'app/artifacts/model_data.joblib'
]

MODEL_PATH = None
for p in POSSIBLE_PATHS:
    if os.path.exists(p):
        MODEL_PATH = p
        break

if MODEL_PATH is None:
    raise FileNotFoundError("Could not find 'model_data.joblib' in standard artifact locations.")

# Load the model and its components
model_data = joblib.load(MODEL_PATH)
model = model_data['model']
scaler = model_data['scaler']
features = model_data['features']
cols_to_scale = model_data['cols_to_scale']

# Human-readable labels for features
FEATURE_LABELS = {
    'age': 'Applicant Age',
    'loan_tenure_months': 'Loan Tenure (Months)',
    'number_of_open_accounts': 'Open Active Accounts',
    'credit_utilization_ratio': 'Credit Card Utilization',
    'loan_to_income': 'Loan-to-Income (LTI) Ratio',
    'delinquency_ratio': 'Delinquency History Ratio',
    'avg_dpd_per_delinquency': 'Average Days Past Due (DPD)',
    'residence_type_Owned': 'Residence: Owned Home',
    'residence_type_Rented': 'Residence: Rented',
    'loan_purpose_Education': 'Purpose: Education Loan',
    'loan_purpose_Home': 'Purpose: Home Loan',
    'loan_purpose_Personal': 'Purpose: Personal Loan',
    'loan_type_Unsecured': 'Loan Security: Unsecured'
}


def prepare_input(age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
                  delinquency_ratio, credit_utilization_ratio, num_open_accounts,
                  residence_type, loan_purpose, loan_type):
    """
    Transforms raw applicant inputs into the scaled feature matrix required by the model.
    """
    loan_to_income = loan_amount / income if income > 0 else 0

    input_data = {
        'age': age,
        'loan_tenure_months': loan_tenure_months,
        'number_of_open_accounts': num_open_accounts,
        'credit_utilization_ratio': credit_utilization_ratio,
        'loan_to_income': loan_to_income,
        'delinquency_ratio': delinquency_ratio,
        'avg_dpd_per_delinquency': avg_dpd_per_delinquency,
        'residence_type_Owned': 1 if residence_type == 'Owned' else 0,
        'residence_type_Rented': 1 if residence_type == 'Rented' else 0,
        'loan_purpose_Education': 1 if loan_purpose == 'Education' else 0,
        'loan_purpose_Home': 1 if loan_purpose == 'Home' else 0,
        'loan_purpose_Personal': 1 if loan_purpose == 'Personal' else 0,
        'loan_type_Unsecured': 1 if loan_type == 'Unsecured' else 0,
        # Additional dummy fields required by the fitted scaler
        'number_of_dependants': 1,
        'years_at_current_address': 1,
        'zipcode': 1,
        'sanction_amount': loan_amount,
        'processing_fee': 1,
        'gst': 1,
        'net_disbursement': loan_amount,
        'principal_outstanding': 1,
        'bank_balance_at_application': 1,
        'number_of_closed_accounts': 1,
        'enquiry_count': 1
    }

    df = pd.DataFrame([input_data])
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])
    df = df[features]
    return df


def calculate_credit_score(input_df, base_score=300, scale_length=600):
    """
    Computes default probability, credit score (300-900), and rating tier.
    """
    x = np.dot(input_df.values, model.coef_.T) + model.intercept_
    default_probability = 1 / (1 + np.exp(-x))
    non_default_probability = 1 - default_probability
    credit_score = base_score + non_default_probability.flatten() * scale_length

    def get_rating(score):
        if 300 <= score < 500:
            return 'Poor'
        elif 500 <= score < 650:
            return 'Average'
        elif 650 <= score < 750:
            return 'Good'
        elif 750 <= score <= 900:
            return 'Excellent'
        else:
            return 'Undefined'

    rating = get_rating(credit_score[0])
    return float(default_probability.flatten()[0]), int(round(credit_score[0])), rating


def predict(age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
            delinquency_ratio, credit_utilization_ratio, num_open_accounts,
            residence_type, loan_purpose, loan_type):
    """
    Standard single prediction interface.
    """
    input_df = prepare_input(
        age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
        delinquency_ratio, credit_utilization_ratio, num_open_accounts,
        residence_type, loan_purpose, loan_type
    )
    return calculate_credit_score(input_df)


def calculate_feature_contributions(age, income, loan_amount, loan_tenure_months,
                                   avg_dpd_per_delinquency, delinquency_ratio,
                                   credit_utilization_ratio, num_open_accounts,
                                   residence_type, loan_purpose, loan_type):
    """
    Computes linear feature log-odds contributions (w_i * x_i) to explain why the score is high or low.
    Negative log-odds = Reduces Default Risk (Increases Score)
    Positive log-odds = Increases Default Risk (Lowers Score)
    """
    input_df = prepare_input(
        age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
        delinquency_ratio, credit_utilization_ratio, num_open_accounts,
        residence_type, loan_purpose, loan_type
    )

    scaled_vals = input_df.iloc[0].values
    weights = model.coef_[0]
    contributions = weights * scaled_vals

    df_contrib = pd.DataFrame({
        'feature_key': features,
        'feature_name': [FEATURE_LABELS.get(f, f) for f in features],
        'raw_scaled_value': scaled_vals,
        'weight': weights,
        'log_odds_contribution': contributions
    })

    # Invert log-odds contribution so positive value represents positive score impact
    df_contrib['score_impact'] = -df_contrib['log_odds_contribution']
    df_contrib['impact_direction'] = np.where(
        df_contrib['score_impact'] >= 0, 'Positive (Boosts Score)', 'Negative (Increases Risk)'
    )
    df_contrib['abs_impact'] = df_contrib['score_impact'].abs()
    df_contrib = df_contrib.sort_values(by='abs_impact', ascending=False).reset_index(drop=True)

    return df_contrib


def get_recommendation(credit_score, default_probability):
    """
    Returns automated underwriting decision, risk category, pricing guidelines, and notes.
    """
    if credit_score >= 750:
        return {
            'decision': 'APPROVE - TIER 1 (PRIME)',
            'status': 'Approved',
            'color': '#10B981',  # Emerald green
            'bg_color': 'rgba(16, 185, 129, 0.12)',
            'risk_level': 'Low Risk',
            'recommended_apr': '8.49% - 10.25%',
            'max_sanction_multiplier': '100% of requested amount',
            'summary': 'Applicant exhibits strong financial discipline, minimal delinquency history, and high repayment reliability.',
            'terms': 'Zero processing fee surcharge. Fast-track disbursal eligible.'
        }
    elif credit_score >= 650:
        return {
            'decision': 'APPROVE - TIER 2 (STANDARD)',
            'status': 'Approved',
            'color': '#3B82F6',  # Blue
            'bg_color': 'rgba(59, 130, 246, 0.12)',
            'risk_level': 'Moderate-Low Risk',
            'recommended_apr': '10.50% - 12.75%',
            'max_sanction_multiplier': '90% - 100% of requested amount',
            'summary': 'Good credit standing with moderate leverage. Meets all standard lending criteria.',
            'terms': 'Standard processing fees and standard underwriting checks.'
        }
    elif credit_score >= 500:
        return {
            'decision': 'CONDITIONAL APPROVAL / REVIEW',
            'status': 'Review Required',
            'color': '#F59E0B',  # Amber
            'bg_color': 'rgba(245, 158, 11, 0.12)',
            'risk_level': 'Moderate-High Risk',
            'recommended_apr': '13.50% - 16.50%',
            'max_sanction_multiplier': '60% - 75% of requested amount',
            'summary': 'Elevated debt obligations or past delinquency observed. Requires additional risk mitigation.',
            'terms': 'Recommend mandatory co-signer, additional collateral, or shortening tenure.'
        }
    else:
        return {
            'decision': 'DECLINE / HIGH RISK REJECTION',
            'status': 'Declined',
            'color': '#EF4444',  # Red
            'bg_color': 'rgba(239, 68, 68, 0.12)',
            'risk_level': 'High Default Risk',
            'recommended_apr': 'N/A (Exceeds Risk Tolerance)',
            'max_sanction_multiplier': '0% (Decline)',
            'summary': 'Significant default probability driven by high credit utilization, severe DPD, or excessive leverage.',
            'terms': 'Refer to credit counseling or secured micro-credit program with 100% liquid collateral.'
        }


def calculate_financial_metrics(loan_amount, income, loan_tenure_months, rating):
    """
    Computes loan EMI, total interest, total repayment, and debt service metrics.
    """
    # Base risk pricing by tier
    apr_mapping = {
        'Excellent': 9.5,
        'Good': 11.5,
        'Average': 14.5,
        'Poor': 18.0
    }
    annual_rate = apr_mapping.get(rating, 12.0)
    monthly_rate = (annual_rate / 100) / 12

    if loan_tenure_months > 0 and monthly_rate > 0:
        emi = (loan_amount * monthly_rate * ((1 + monthly_rate) ** loan_tenure_months)) / (
            ((1 + monthly_rate) ** loan_tenure_months) - 1
        )
        total_payment = emi * loan_tenure_months
        total_interest = total_payment - loan_amount
    else:
        emi = loan_amount / max(loan_tenure_months, 1)
        total_interest = 0
        total_payment = loan_amount

    monthly_income = income / 12 if income > 0 else 1
    dti_ratio = (emi / monthly_income) * 100 if monthly_income > 0 else 0
    lti_ratio = loan_amount / income if income > 0 else 0

    return {
        'annual_rate': annual_rate,
        'monthly_emi': float(emi),
        'total_interest': float(total_interest),
        'total_payment': float(total_payment),
        'dti_ratio': float(dti_ratio),
        'lti_ratio': float(lti_ratio)
    }


def batch_predict_dataframe(df_input):
    """
    Accepts a pandas DataFrame containing batch loan applicant records,
    validates/maps column names, executes vectorised predictions,
    and returns an augmented DataFrame with credit scores, ratings, and decisions.
    """
    df = df_input.copy()

    # Normalize column names
    col_map = {
        'Age': 'age',
        'Income': 'income',
        'Loan Amount': 'loan_amount',
        'Loan_Amount': 'loan_amount',
        'Loan Tenure': 'loan_tenure_months',
        'Loan_Tenure': 'loan_tenure_months',
        'Loan_Tenure_Months': 'loan_tenure_months',
        'Avg DPD': 'avg_dpd_per_delinquency',
        'Avg_DPD': 'avg_dpd_per_delinquency',
        'Delinquency Ratio': 'delinquency_ratio',
        'Delinquency_Ratio': 'delinquency_ratio',
        'Credit Utilization Ratio': 'credit_utilization_ratio',
        'Credit_Utilization_Ratio': 'credit_utilization_ratio',
        'Open Loan Accounts': 'number_of_open_accounts',
        'Open_Accounts': 'number_of_open_accounts',
        'Residence Type': 'residence_type',
        'Residence_Type': 'residence_type',
        'Loan Purpose': 'loan_purpose',
        'Loan_Purpose': 'loan_purpose',
        'Loan Type': 'loan_type',
        'Loan_Type': 'loan_type'
    }
    df = df.rename(columns=col_map)

    # Defaults for missing columns if any
    defaults = {
        'age': 30,
        'income': 1000000,
        'loan_amount': 1500000,
        'loan_tenure_months': 36,
        'avg_dpd_per_delinquency': 0,
        'delinquency_ratio': 0,
        'credit_utilization_ratio': 25,
        'number_of_open_accounts': 2,
        'residence_type': 'Owned',
        'loan_purpose': 'Personal',
        'loan_type': 'Secured',
        'number_of_dependants': 1,
        'years_at_current_address': 1,
        'zipcode': 1,
        'sanction_amount': 1500000,
        'processing_fee': 1,
        'gst': 1,
        'net_disbursement': 1500000,
        'principal_outstanding': 1,
        'bank_balance_at_application': 1,
        'number_of_closed_accounts': 1,
        'enquiry_count': 1
    }

    for col, def_val in defaults.items():
        if col not in df.columns:
            df[col] = def_val

    # Compute loan_to_income
    df['loan_to_income'] = np.where(df['income'] > 0, df['loan_amount'] / df['income'], 0)

    # One-hot flags
    df['residence_type_Owned'] = (df['residence_type'] == 'Owned').astype(int)
    df['residence_type_Rented'] = (df['residence_type'] == 'Rented').astype(int)
    df['loan_purpose_Education'] = (df['loan_purpose'] == 'Education').astype(int)
    df['loan_purpose_Home'] = (df['loan_purpose'] == 'Home').astype(int)
    df['loan_purpose_Personal'] = (df['loan_purpose'] == 'Personal').astype(int)
    df['loan_type_Unsecured'] = (df['loan_type'] == 'Unsecured').astype(int)

    # Prepare DataFrame for scaling
    df_scale = df.copy()
    df_scale[cols_to_scale] = scaler.transform(df_scale[cols_to_scale])
    df_feat = df_scale[features]

    # Predict
    x = np.dot(df_feat.values, model.coef_.T) + model.intercept_
    default_probs = 1 / (1 + np.exp(-x))
    non_default_probs = 1 - default_probs
    credit_scores = 300 + non_default_probs.flatten() * 600

    results_df = df_input.copy()
    results_df['Default_Probability'] = np.round(default_probs.flatten(), 4)
    results_df['Credit_Score'] = np.round(credit_scores).astype(int)

    def classify_row(score):
        if score >= 750:
            return 'Excellent', 'Approved (Prime)'
        elif score >= 650:
            return 'Good', 'Approved (Standard)'
        elif score >= 500:
            return 'Average', 'Conditional Approval'
        else:
            return 'Poor', 'Declined (High Risk)'

    ratings_decisions = [classify_row(s) for s in results_df['Credit_Score']]
    results_df['Risk_Rating'] = [r[0] for r in ratings_decisions]
    results_df['Underwriting_Decision'] = [r[1] for r in ratings_decisions]

    return results_df