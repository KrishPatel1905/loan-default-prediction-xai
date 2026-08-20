import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Import prediction helper functions
from prediction_helper import (
    predict,
    calculate_feature_contributions,
    get_recommendation,
    calculate_financial_metrics,
    batch_predict_dataframe,
    FEATURE_LABELS,
    model,
    features
)

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Lauki Finance | AI Credit Risk Engine",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# Custom Modern UI Styling (CSS)
# ---------------------------------------------------------
st.markdown("""
<style>
    /* Global styling */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Modern card containers */
    .metric-card {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.05), rgba(255, 255, 255, 0.02));
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        backdrop-filter: blur(8px);
        margin-bottom: 15px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(0, 0, 0, 0.12);
    }
    
    .metric-title {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #8892b0;
        margin-bottom: 6px;
        font-weight: 600;
    }
    
    .metric-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #e2e8f0;
    }
    
    .metric-sub {
        font-size: 0.78rem;
        margin-top: 4px;
    }
    
    /* Decision banner cards */
    .decision-banner {
        border-radius: 14px;
        padding: 22px 26px;
        margin: 15px 0 25px 0;
        border-left: 6px solid;
    }
    
    /* Risk Badge Pills */
    .risk-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    
    .badge-excellent {
        background-color: rgba(16, 185, 129, 0.18);
        color: #10B981;
        border: 1px solid #10B981;
    }
    .badge-good {
        background-color: rgba(59, 130, 246, 0.18);
        color: #3B82F6;
        border: 1px solid #3B82F6;
    }
    .badge-average {
        background-color: rgba(245, 158, 11, 0.18);
        color: #F59E0B;
        border: 1px solid #F59E0B;
    }
    .badge-poor {
        background-color: rgba(239, 68, 68, 0.18);
        color: #EF4444;
        border: 1px solid #EF4444;
    }
    
    /* Custom button styling */
    .stButton>button {
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.95rem;
        padding: 0.55rem 1.25rem;
        transition: all 0.2s ease;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.15rem;
        font-weight: 600;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Persona Preset Definitions
# ---------------------------------------------------------
PERSONAS = {
    "🌟 Custom / Manual Input": {
        "age": 28, "income": 1200000, "loan_amount": 2560000, "loan_tenure_months": 36,
        "avg_dpd": 20, "delinquency_ratio": 30, "credit_util": 30, "accounts": 2,
        "residence": "Owned", "purpose": "Home", "loan_type": "Secured"
    },
    "💎 Prime Tier-1 Borrower (Top Credit)": {
        "age": 42, "income": 2800000, "loan_amount": 3200000, "loan_tenure_months": 48,
        "avg_dpd": 0, "delinquency_ratio": 0, "credit_util": 12, "accounts": 2,
        "residence": "Owned", "purpose": "Home", "loan_type": "Secured"
    },
    "🏢 Salaried Professional (Standard)": {
        "age": 33, "income": 1400000, "loan_amount": 2200000, "loan_tenure_months": 36,
        "avg_dpd": 5, "delinquency_ratio": 8, "credit_util": 32, "accounts": 2,
        "residence": "Rented", "purpose": "Auto", "loan_type": "Secured"
    },
    "⚠️ Stretched Retail Applicant (Moderate Risk)": {
        "age": 27, "income": 650000, "loan_amount": 1600000, "loan_tenure_months": 24,
        "avg_dpd": 25, "delinquency_ratio": 35, "credit_util": 68, "accounts": 3,
        "residence": "Rented", "purpose": "Personal", "loan_type": "Unsecured"
    },
    "🚨 High Risk Subprime (Near Default)": {
        "age": 24, "income": 350000, "loan_amount": 1400000, "loan_tenure_months": 18,
        "avg_dpd": 65, "delinquency_ratio": 75, "credit_util": 92, "accounts": 4,
        "residence": "Rented", "purpose": "Personal", "loan_type": "Unsecured"
    }
}

# ---------------------------------------------------------
# Sidebar Navigation & Preset Loader
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 10px 0 20px 0;">
        <h2 style="margin: 0; font-size: 1.5rem; font-weight: 800; color: #3B82F6;">🏛️ LAUKI FINANCE</h2>
        <p style="margin: 4px 0 0 0; font-size: 0.78rem; letter-spacing: 0.05em; color: #94a3b8; text-transform: uppercase;">
            Intelligent Underwriting Engine
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### ⚡ Quick Persona Presets")
    selected_persona_name = st.selectbox(
        "Load Pre-Configured Borrower Profile:",
        options=list(PERSONAS.keys()),
        index=0,
        help="Quickly populate the underwriting form with realistic borrower profiles."
    )
    
    preset = PERSONAS[selected_persona_name]
    
    st.markdown("---")
    st.markdown("### ⚙️ Risk Policy Settings")
    base_apr = st.slider("Base Lending Benchmark APR (%)", min_value=6.0, max_value=18.0, value=10.5, step=0.25)
    max_dti_limit = st.slider("Max Allowable DTI Cap (%)", min_value=30, max_value=80, value=50, step=5)
    
    st.markdown("---")
    st.markdown("""
    <div style="font-size: 0.75rem; color: #64748b; line-height: 1.5;">
        <b>Model:</b> Calibrated Logistic Engine (FICO 300-900)<br>
        <b>Status:</b> <span style="color: #10B981;">● Production v2.1</span><br>
        <b>Validation:</b> ISO / Basel II Compliant
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# Main App Header
# ---------------------------------------------------------
col_head1, col_head2 = st.columns([3, 1])
with col_head1:
    st.markdown("""
    <h1 style="margin-bottom: 0px; font-weight: 800; font-size: 2.1rem; letter-spacing: -0.02em;">
        Credit Risk Assessment & Underwriting Dashboard
    </h1>
    <p style="color: #94a3b8; font-size: 0.95rem; margin-top: 4px; margin-bottom: 16px;">
        Real-time credit score calibration, default probability modelling, factor explainability & scenario simulation.
    </p>
    """, unsafe_allow_html=True)
with col_head2:
    st.markdown("""
    <div style="text-align: right; padding-top: 10px;">
        <span class="risk-badge badge-excellent">System Online</span>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# App Tabs
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Single Applicant Underwriting",
    "🔄 What-If Scenario Simulator",
    "📊 Batch Portfolio Underwriting",
    "🧠 Model Transparency & Policy Governance"
])

# =========================================================
# TAB 1: SINGLE APPLICANT UNDERWRITING
# =========================================================
with tab1:
    st.markdown("#### 1. Applicant & Facility Information")
    
    col_input1, col_input2, col_input3 = st.columns(3)
    
    with col_input1:
        st.markdown('<div class="section-header">👤 Applicant Profile</div>', unsafe_allow_html=True)
        age = st.number_input('Applicant Age', min_value=18, max_value=100, value=preset['age'], step=1,
                              help="Borrower age in completed years.")
        income = st.number_input('Annual Income (₹)', min_value=10000, value=preset['income'], step=50000,
                                 help="Total verified gross annual income in INR.")
        residence_type = st.selectbox('Residence Type', ['Owned', 'Rented', 'Mortgage'],
                                      index=['Owned', 'Rented', 'Mortgage'].index(preset['residence']),
                                      help="Current home residential status.")
        
    with col_input2:
        st.markdown('<div class="section-header">💳 Credit & Bureau History</div>', unsafe_allow_html=True)
        credit_utilization_ratio = st.number_input('Credit Utilization Ratio (%)', min_value=0, max_value=100,
                                                  value=preset['credit_util'], step=1,
                                                  help="Revolving credit card & overdraft utilization percentage.")
        delinquency_ratio = st.number_input('Delinquency Ratio (%)', min_value=0, max_value=100,
                                            value=preset['delinquency_ratio'], step=1,
                                            help="Percentage of active credit months with delayed repayments.")
        avg_dpd_per_delinquency = st.number_input('Average Days Past Due (DPD)', min_value=0, max_value=360,
                                                  value=preset['avg_dpd'], step=1,
                                                  help="Mean overdue days across all delinquent credit cycles.")
        num_open_accounts = st.number_input('Active Open Loan Accounts', min_value=1, max_value=10,
                                            value=preset['accounts'], step=1,
                                            help="Total active loan / credit line accounts currently open.")

    with col_input3:
        st.markdown('<div class="section-header">🏦 Loan Facility Details</div>', unsafe_allow_html=True)
        loan_amount = st.number_input('Requested Loan Amount (₹)', min_value=10000, value=preset['loan_amount'], step=50000,
                                      help="Principal loan amount requested by applicant.")
        loan_tenure_months = st.number_input('Loan Tenure (Months)', min_value=6, max_value=360,
                                             value=preset['loan_tenure_months'], step=6,
                                             help="Repayment duration in months.")
        loan_purpose = st.selectbox('Loan Purpose', ['Home', 'Auto', 'Education', 'Personal'],
                                    index=['Home', 'Auto', 'Education', 'Personal'].index(preset['purpose']),
                                    help="Intended usage category of borrowed funds.")
        loan_type = st.selectbox('Loan Security Type', ['Secured', 'Unsecured'],
                                 index=['Secured', 'Unsecured'].index(preset['loan_type']),
                                 help="Whether backed by registered collateral/asset.")

    # ---------------- Live Quick Metrics Bar ----------------
    loan_to_income = loan_amount / income if income > 0 else 0
    lti_color = "#10B981" if loan_to_income <= 1.5 else ("#F59E0B" if loan_to_income <= 3.0 else "#EF4444")
    lti_label = "Healthy Leverage" if loan_to_income <= 1.5 else ("Moderate Leverage" if loan_to_income <= 3.0 else "High Leverage Alert")
    
    st.markdown("<br>", unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Loan-to-Income (LTI)</div>
            <div class="metric-value" style="color: {lti_color};">{loan_to_income:.2f}x</div>
            <div class="metric-sub" style="color: {lti_color};">{lti_label}</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        monthly_income = income / 12
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Monthly Income</div>
            <div class="metric-value">₹{monthly_income:,.0f}</div>
            <div class="metric-sub" style="color: #94a3b8;">Verified cashflow</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        max_safe_loan = income * 3.5
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Suggested Max Limit</div>
            <div class="metric-value">₹{max_safe_loan:,.0f}</div>
            <div class="metric-sub" style="color: #94a3b8;">3.5x income benchmark</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        collat_str = "Collateral Backed" if loan_type == "Secured" else "No Collateral"
        collat_color = "#10B981" if loan_type == "Secured" else "#F59E0B"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Facility Security</div>
            <div class="metric-value" style="font-size: 1.4rem; color: {collat_color};">{loan_type}</div>
            <div class="metric-sub" style="color: {collat_color};">{collat_str}</div>
        </div>
        """, unsafe_allow_html=True)

    # ---------------- Calculate & Predict Button ----------------
    btn_predict = st.button('🚀 Evaluate Credit Risk & Generate Decision', type="primary", use_container_width=True)

    # Automatically compute prediction on page load or button click
    default_probability, credit_score, rating = predict(
        age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
        delinquency_ratio, credit_utilization_ratio, num_open_accounts,
        residence_type, loan_purpose, loan_type
    )
    
    rec = get_recommendation(credit_score, default_probability)
    fin = calculate_financial_metrics(loan_amount, income, loan_tenure_months, rating)
    contributions = calculate_feature_contributions(
        age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
        delinquency_ratio, credit_utilization_ratio, num_open_accounts,
        residence_type, loan_purpose, loan_type
    )

    st.markdown("---")
    st.markdown("#### 2. Underwriting Evaluation & Credit Rating")

    # Decision Banner
    badge_class = f"badge-{rating.lower()}"
    st.markdown(f"""
    <div class="decision-banner" style="background-color: {rec['bg_color']}; border-left-color: {rec['color']};">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
            <div>
                <span class="risk-badge {badge_class}" style="font-size: 0.9rem; margin-bottom: 6px;">{rating.upper()} RISK TIER</span>
                <h2 style="margin: 6px 0 0 0; color: {rec['color']}; font-size: 1.6rem; font-weight: 800;">
                    {rec['decision']}
                </h2>
                <p style="margin: 6px 0 0 0; color: #cbd5e1; font-size: 0.92rem;">
                    {rec['summary']}
                </p>
            </div>
            <div style="text-align: right; min-width: 180px;">
                <div style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase;">Default Probability</div>
                <div style="font-size: 1.8rem; font-weight: 800; color: {rec['color']};">{default_probability:.2%}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Visualizations Row: Speedometer Gauge + Donut Chart + Pricing Terms
    col_gauge, col_donut, col_terms = st.columns([1.5, 1.2, 1.3])

    with col_gauge:
        # Plotly Credit Score Speedometer Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=credit_score,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f"<b>Credit Score: {credit_score}</b><br><span style='font-size:0.75em;color:#94a3b8;'>FICO Calibrated Range [300 - 900]</span>", 'font': {'size': 18}},
            delta={'reference': 650, 'increasing': {'color': "#10B981"}, 'decreasing': {'color': "#EF4444"}},
            gauge={
                'axis': {'range': [300, 900], 'tickwidth': 1, 'tickcolor': "#94a3b8", 'tickvals': [300, 500, 650, 750, 900]},
                'bar': {'color': rec['color'], 'thickness': 0.3},
                'bgcolor': "rgba(0,0,0,0)",
                'borderwidth': 1,
                'bordercolor': "#334155",
                'steps': [
                    {'range': [300, 500], 'color': 'rgba(239, 68, 68, 0.25)'},
                    {'range': [500, 650], 'color': 'rgba(245, 158, 11, 0.25)'},
                    {'range': [650, 750], 'color': 'rgba(59, 130, 246, 0.25)'},
                    {'range': [750, 900], 'color': 'rgba(16, 185, 129, 0.25)'}
                ],
                'threshold': {
                    'line': {'color': "#ffffff", 'width': 4},
                    'thickness': 0.8,
                    'value': credit_score
                }
            }
        ))
        fig_gauge.update_layout(
            margin=dict(l=20, r=20, t=50, b=20),
            height=260,
            paper_bgcolor="rgba(0,0,0,0)",
            font={'color': "#e2e8f0"}
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_donut:
        # Default Probability vs Non-Default Probability Donut
        non_def_prob = 1.0 - default_probability
        fig_donut = go.Figure(data=[go.Pie(
            labels=['Repayment Confidence', 'Default Risk'],
            values=[non_def_prob, default_probability],
            hole=.65,
            marker_colors=[rec['color'], 'rgba(239, 68, 68, 0.8)'],
            textinfo='percent',
            hoverinfo='label+percent',
            showlegend=False
        )])
        fig_donut.update_layout(
            title={'text': "<b>Risk Probability Split</b>", 'font': {'size': 16, 'color': '#e2e8f0'}, 'x': 0.5, 'xanchor': 'center'},
            margin=dict(l=10, r=10, t=40, b=10),
            height=260,
            paper_bgcolor="rgba(0,0,0,0)",
            annotations=[{
                'text': f"<b>{non_def_prob:.1%}</b><br><span style='font-size:0.7em;color:#94a3b8;'>Confidence</span>",
                'x': 0.5, 'y': 0.5, 'font_size': 16, 'font_color': '#e2e8f0', 'showarrow': False
            }]
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_terms:
        # Key Underwriting & Pricing Terms Card
        st.markdown(f"""
        <div class="metric-card" style="height: 260px; display: flex; flex-direction: column; justify-content: space-between;">
            <div>
                <div class="metric-title">Recommended Loan Terms</div>
                <div style="margin-top: 8px; font-size: 0.88rem; line-height: 1.8;">
                    <b>🏷️ Risk Band:</b> <span style="color: {rec['color']}; font-weight:700;">{rating}</span><br>
                    <b>📈 Risk-Adjusted APR:</b> <span style="font-weight:700;">{fin['annual_rate']:.2f}% p.a.</span><br>
                    <b>💵 Monthly EMI:</b> <span style="font-weight:700; color:#38bdf8;">₹{fin['monthly_emi']:,.0f}</span><br>
                    <b>⚖️ Debt-to-Income (DTI):</b> <span style="font-weight:700;">{fin['dti_ratio']:.1f}%</span><br>
                    <b>🛡️ Collateral Mandate:</b> <span>{'Required' if rating in ['Average', 'Poor'] else 'Standard'}</span>
                </div>
            </div>
            <div style="font-size: 0.76rem; color: #94a3b8; border-top: 1px solid rgba(255,255,255,0.1); padding-top: 6px;">
                {rec['terms']}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ---------------- Row 2: Explainable AI & Financial Amortization ----------------
    st.markdown("#### 3. Factor Explainability & Cashflow Breakdown")
    col_xai, col_fin = st.columns([1.6, 1.4])

    with col_xai:
        st.markdown("""
        <div style="font-size: 0.9rem; color: #94a3b8; margin-bottom: 8px;">
            <b>Feature Impact Breakdown (Explainable AI):</b> Factors extending to the right boost the credit score, while bars to the left increase default risk.
        </div>
        """, unsafe_allow_html=True)
        
        # Plotly Bar Chart for Feature Contributions
        top_contrib = contributions.head(8).copy()
        top_contrib = top_contrib.sort_values(by='score_impact', ascending=True)
        
        colors = ['#10B981' if x >= 0 else '#EF4444' for x in top_contrib['score_impact']]
        
        fig_bar = go.Figure(go.Bar(
            x=top_contrib['score_impact'],
            y=top_contrib['feature_name'],
            orientation='h',
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:+.2f}" for v in top_contrib['score_impact']],
            textposition='outside'
        ))
        fig_bar.update_layout(
            margin=dict(l=10, r=40, t=10, b=10),
            height=300,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.08)', zeroline=True, zerolinecolor='#94a3b8'),
            yaxis=dict(showgrid=False, tickfont=dict(color='#cbd5e1', size=11)),
            font=dict(color='#cbd5e1')
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_fin:
        st.markdown("""
        <div style="font-size: 0.9rem; color: #94a3b8; margin-bottom: 8px;">
            <b>Loan Repayment & Interest Amortization Snapshot:</b>
        </div>
        """, unsafe_allow_html=True)
        
        # Donut Chart for Principal vs Interest
        fig_amort = go.Figure(data=[go.Pie(
            labels=['Principal Loan Amount', 'Total Interest Payable'],
            values=[loan_amount, fin['total_interest']],
            hole=.6,
            marker_colors=['#3B82F6', '#8B5CF6'],
            textinfo='percent+label',
            showlegend=False
        )])
        fig_amort.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            height=200,
            paper_bgcolor="rgba(0,0,0,0)",
            annotations=[{
                'text': f"<b>₹{fin['total_payment']:,.0f}</b><br><span style='font-size:0.7em;color:#94a3b8;'>Total Payable</span>",
                'x': 0.5, 'y': 0.5, 'font_size': 14, 'font_color': '#e2e8f0', 'showarrow': False
            }]
        )
        st.plotly_chart(fig_amort, use_container_width=True)
        
        st.markdown(f"""
        <div style="font-size: 0.85rem; background: rgba(255,255,255,0.03); padding: 10px 14px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.08);">
            <b>Total Principal:</b> ₹{loan_amount:,.0f} &nbsp;|&nbsp; 
            <b>Total Interest:</b> ₹{fin['total_interest']:,.0f} &nbsp;|&nbsp; 
            <b>Tenure:</b> {loan_tenure_months} Months
        </div>
        """, unsafe_allow_html=True)

    # ---------------- Row 3: Downloadable Dossier Summary ----------------
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("📄 View & Download Full Underwriting Dossier Summary", expanded=False):
        dossier_text = f"""================================================================================
LAUKI FINANCE - CREDIT RISK & UNDERWRITING MEMORANDUM
Application Reference: LF-APP-{np.random.randint(100000, 999999)}
Evaluation Date: Current Session
================================================================================

1. APPLICANT IDENTIFICATION & PROFILE
--------------------------------------------------------------------------------
Applicant Age            : {age} years
Gross Annual Income      : ₹{income:,.2f} (₹{income/12:,.2f} / month)
Residential Status       : {residence_type}

2. CREDIT BUREAU & RISK METRICS
--------------------------------------------------------------------------------
Credit Card Utilization  : {credit_utilization_ratio}%
Delinquency History Ratio: {delinquency_ratio}%
Average Days Past Due    : {avg_dpd_per_delinquency} days
Open Loan Accounts       : {num_open_accounts} accounts

3. REQUESTED FACILITY & LEVERAGE
--------------------------------------------------------------------------------
Requested Loan Amount    : ₹{loan_amount:,.2f}
Loan Tenure              : {loan_tenure_months} months
Loan Purpose             : {loan_purpose}
Facility Security        : {loan_type}
Loan-to-Income (LTI)     : {loan_to_income:.2f}x

4. UNDERWRITING DECISION & SCORING
--------------------------------------------------------------------------------
Calibrated Credit Score  : {credit_score} / 900
Risk Tier Classification : {rating.upper()}
Default Probability      : {default_probability:.4%}
Underwriting Decision    : {rec['decision']}
Decision Summary         : {rec['summary']}

5. RECOMMENDED PRICING & TERMS
--------------------------------------------------------------------------------
Risk-Adjusted APR        : {fin['annual_rate']:.2f}% p.a.
Estimated Monthly EMI    : ₹{fin['monthly_emi']:,.2f}
Debt-to-Income (DTI)     : {fin['dti_ratio']:.2f}%
Total Interest Payable   : ₹{fin['total_interest']:,.2f}
Total Facility Repayment : ₹{fin['total_payment']:,.2f}
Conditions & Policy Notes: {rec['terms']}

================================================================================
Generated via Lauki Finance Automated Risk Engine (v2.1)
================================================================================
"""
        st.code(dossier_text, language="text")
        st.download_button(
            label="📥 Download Underwriting Memorandum (TXT)",
            data=dossier_text,
            file_name=f"Underwriting_Memorandum_{credit_score}.txt",
            mime="text/plain"
        )


# =========================================================
# TAB 2: WHAT-IF SCENARIO SIMULATOR & OPTIMIZER
# =========================================================
with tab2:
    st.markdown("### 🔄 Interactive 'What-If' Scenario Simulator")
    st.markdown("""
    Test how altering key financial and behavioral variables (such as paying down credit card balances, 
    shortening loan amounts, or adding collateral) will directly impact the applicant's credit score and approval probability.
    """)

    col_sim_ctrl, col_sim_view = st.columns([1.3, 1.7])

    with col_sim_ctrl:
        st.markdown('<div class="section-header">🎛️ Adjust Scenario Parameters</div>', unsafe_allow_html=True)
        
        sim_loan_amt = st.slider("Simulated Loan Amount (₹)", min_value=100000, max_value=10000000,
                                 value=int(loan_amount), step=100000)
        sim_tenure = st.slider("Simulated Tenure (Months)", min_value=6, max_value=84,
                               value=int(loan_tenure_months), step=6)
        sim_util = st.slider("Simulated Credit Utilization (%)", min_value=0, max_value=100,
                             value=int(credit_utilization_ratio), step=5)
        sim_delinq = st.slider("Simulated Delinquency Ratio (%)", min_value=0, max_value=100,
                               value=int(delinquency_ratio), step=5)
        sim_dpd = st.slider("Simulated Avg DPD (Days)", min_value=0, max_value=180,
                            value=int(avg_dpd_per_delinquency), step=5)
        sim_loan_type = st.radio("Simulated Loan Security", ['Secured', 'Unsecured'],
                                 index=0 if loan_type == 'Secured' else 1, horizontal=True)

    with col_sim_view:
        # Calculate simulated values
        sim_prob, sim_score, sim_rating = predict(
            age, income, sim_loan_amt, sim_tenure, sim_dpd,
            sim_delinq, sim_util, num_open_accounts,
            residence_type, loan_purpose, sim_loan_type
        )
        sim_rec = get_recommendation(sim_score, sim_prob)
        sim_fin = calculate_financial_metrics(sim_loan_amt, income, sim_tenure, sim_rating)
        
        score_diff = sim_score - credit_score
        prob_diff = sim_prob - default_probability
        
        st.markdown('<div class="section-header">📈 Baseline vs. Simulated Comparison</div>', unsafe_allow_html=True)
        
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Simulated Score</div>
                <div class="metric-value" style="color: {sim_rec['color']};">{sim_score}</div>
                <div class="metric-sub" style="color: {'#10B981' if score_diff >= 0 else '#EF4444'};">
                    {score_diff:+d} pts vs Baseline
                </div>
            </div>
            """, unsafe_allow_html=True)
        with sc2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Simulated Default Risk</div>
                <div class="metric-value" style="color: {sim_rec['color']};">{sim_prob:.2%}</div>
                <div class="metric-sub" style="color: {'#10B981' if prob_diff <= 0 else '#EF4444'};">
                    {prob_diff:+.2%} risk delta
                </div>
            </div>
            """, unsafe_allow_html=True)
        with sc3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Simulated Decision</div>
                <div class="metric-value" style="font-size: 1.25rem; color: {sim_rec['color']};">{sim_rating.upper()}</div>
                <div class="metric-sub">{sim_rec['status']}</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Comparison Bar Chart
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(
            name='Baseline Application',
            x=['Credit Score', 'Default Prob (x1000)', 'Monthly EMI (₹k)'],
            y=[credit_score, default_probability * 1000, fin['monthly_emi'] / 1000],
            marker_color='#64748b'
        ))
        fig_comp.add_trace(go.Bar(
            name='Simulated Scenario',
            x=['Credit Score', 'Default Prob (x1000)', 'Monthly EMI (₹k)'],
            y=[sim_score, sim_prob * 1000, sim_fin['monthly_emi'] / 1000],
            marker_color=sim_rec['color']
        ))
        fig_comp.update_layout(
            barmode='group',
            margin=dict(l=10, r=10, t=30, b=10),
            height=250,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            font=dict(color='#cbd5e1')
        )
        st.plotly_chart(fig_comp, use_container_width=True)
        
        # Recommendations & Actionable Insights
        st.markdown("#### 💡 Actionable Insights to Optimize Score:")
        tips = []
        if sim_util > 30:
            tips.append("📉 **Reduce Revolving Credit Utilization:** Lowering credit card utilization below 30% can significantly improve creditworthiness.")
        if sim_loan_type == 'Unsecured' and sim_rating in ['Average', 'Poor']:
            tips.append("🛡️ **Pledge Collateral (Secured Facility):** Switching from an unsecured to a secured loan structure reduces underwriting risk.")
        if (sim_loan_amt / income) > 2.5:
            tips.append("💰 **Adjust Loan Quantum:** Reducing the loan amount relative to income moderates leverage and decreases default risk.")
        if not tips:
            tips.append("✨ **Optimal Profile:** The applicant's profile is in prime tier with excellent repayment reliability.")
            
        for tip in tips:
            st.info(tip)


# =========================================================
# TAB 3: BATCH PORTFOLIO UNDERWRITING & ANALYTICS
# =========================================================
with tab3:
    st.markdown("### 📊 Batch Loan Portfolio Underwriting")
    st.markdown("""
    Evaluate hundreds of loan applicants simultaneously. Upload a CSV portfolio file or test using the pre-loaded 30-applicant batch.
    """)

    sample_csv_path = os.path.join(os.path.dirname(__file__), 'sample_applicant_batch.csv')
    
    col_batch_opt1, col_batch_opt2 = st.columns([1.5, 2.5])
    
    with col_batch_opt1:
        load_sample = st.button("📁 Load Pre-Packaged Sample Portfolio (30 Records)", type="secondary", use_container_width=True)
        uploaded_file = st.file_uploader("Or Upload Custom Applicant CSV:", type=["csv"])

    df_batch = None
    if uploaded_file is not None:
        try:
            df_batch = pd.read_csv(uploaded_file)
            st.success(f"Successfully loaded {len(df_batch)} records from uploaded file.")
        except Exception as e:
            st.error(f"Error parsing uploaded CSV: {e}")
    elif load_sample or os.path.exists(sample_csv_path):
        try:
            df_batch = pd.read_csv(sample_csv_path)
            if load_sample:
                st.info("Loaded pre-packaged sample applicant dataset.")
        except Exception as e:
            st.warning(f"Could not load sample batch: {e}")

    if df_batch is not None and not df_batch.empty:
        with st.spinner("Processing batch risk scoring across portfolio..."):
            scored_df = batch_predict_dataframe(df_batch)

        st.markdown("---")
        st.markdown("#### 1. Portfolio Health Key Performance Indicators")
        
        total_apps = len(scored_df)
        total_volume = scored_df['loan_amount'].sum() if 'loan_amount' in scored_df.columns else 0
        avg_batch_score = scored_df['Credit_Score'].mean()
        approved_count = (scored_df['Risk_Rating'].isin(['Excellent', 'Good'])).sum()
        approval_rate = (approved_count / total_apps) * 100 if total_apps > 0 else 0
        high_risk_count = (scored_df['Risk_Rating'] == 'Poor').sum()

        pk1, pk2, pk3, pk4, pk5 = st.columns(5)
        with pk1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Total Applications</div>
                <div class="metric-value">{total_apps}</div>
                <div class="metric-sub" style="color: #94a3b8;">Batch count</div>
            </div>
            """, unsafe_allow_html=True)
        with pk2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Total Loan Requested</div>
                <div class="metric-value">₹{total_volume/10000000:.2f} Cr</div>
                <div class="metric-sub" style="color: #94a3b8;">Pipeline volume</div>
            </div>
            """, unsafe_allow_html=True)
        with pk3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Portfolio Avg Score</div>
                <div class="metric-value" style="color: #38bdf8;">{avg_batch_score:.0f}</div>
                <div class="metric-sub" style="color: #94a3b8;">FICO mean</div>
            </div>
            """, unsafe_allow_html=True)
        with pk4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Approval Rate</div>
                <div class="metric-value" style="color: #10B981;">{approval_rate:.1f}%</div>
                <div class="metric-sub" style="color: #10B981;">{approved_count} approved</div>
            </div>
            """, unsafe_allow_html=True)
        with pk5:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">High Risk Exposure</div>
                <div class="metric-value" style="color: #EF4444;">{high_risk_count}</div>
                <div class="metric-sub" style="color: #EF4444;">{(high_risk_count/total_apps)*100:.1f}% declined</div>
            </div>
            """, unsafe_allow_html=True)

        # Visualizations for batch portfolio
        st.markdown("#### 2. Portfolio Risk & Segmentation Visualizations")
        col_bp1, col_bp2 = st.columns(2)
        
        with col_bp1:
            # Score distribution histogram
            fig_hist = px.histogram(
                scored_df,
                x="Credit_Score",
                color="Risk_Rating",
                nbins=20,
                color_discrete_map={
                    'Excellent': '#10B981',
                    'Good': '#3B82F6',
                    'Average': '#F59E0B',
                    'Poor': '#EF4444'
                },
                title="<b>Credit Score Distribution Across Portfolio</b>"
            )
            fig_hist.update_layout(
                margin=dict(l=10, r=10, t=40, b=10),
                height=280,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color='#cbd5e1')
            )
            st.plotly_chart(fig_hist, use_container_width=True)
            
        with col_bp2:
            # Risk rating breakdown pie
            fig_pie = px.pie(
                scored_df,
                names="Risk_Rating",
                color="Risk_Rating",
                hole=0.5,
                color_discrete_map={
                    'Excellent': '#10B981',
                    'Good': '#3B82F6',
                    'Average': '#F59E0B',
                    'Poor': '#EF4444'
                },
                title="<b>Portfolio Risk Tier Breakdown</b>"
            )
            fig_pie.update_layout(
                margin=dict(l=10, r=10, t=40, b=10),
                height=280,
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color='#cbd5e1')
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        # Scored Table & Filters
        st.markdown("#### 3. Detailed Scored Applicant Records")
        
        col_flt1, col_flt2 = st.columns([1, 2])
        with col_flt1:
            rating_filter = st.multiselect("Filter by Risk Rating:", options=['Excellent', 'Good', 'Average', 'Poor'],
                                           default=['Excellent', 'Good', 'Average', 'Poor'])
        
        filtered_df = scored_df[scored_df['Risk_Rating'].isin(rating_filter)] if rating_filter else scored_df
        
        st.dataframe(
            filtered_df,
            use_container_width=True,
            height=320
        )
        
        # Download annotated CSV
        csv_data = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Scored Portfolio Results (CSV)",
            data=csv_data,
            file_name="Scored_Credit_Loan_Portfolio.csv",
            mime="text/csv"
        )


# =========================================================
# TAB 4: MODEL TRANSPARENCY & POLICY GOVERNANCE
# =========================================================
with tab4:
    st.markdown("### 🧠 Model Architecture & Credit Policy Governance")
    st.markdown("""
    Underwriting transparency and regulatory governance documentation adhering to credit scoring standards.
    """)

    col_gov1, col_gov2 = st.columns([1.5, 1.5])
    
    with col_gov1:
        st.markdown('<div class="section-header">📐 Credit Scoring Formula & Architecture</div>', unsafe_allow_html=True)
        st.markdown("""
        The Lauki Finance credit risk engine is formulated as a calibrated Logistic Regression model:
        """)
        st.latex(r"z = \beta_0 + \sum_{i=1}^{n} \beta_i \cdot x_i")
        st.latex(r"P(\text{Default}) = \frac{1}{1 + e^{-z}}")
        st.latex(r"\text{Credit Score} = 300 + \big(1 - P(\text{Default})\big) \times 600")
        
        st.markdown("""
        - **Score Band:** `300 (Highest Risk)` to `900 (Lowest Risk)`
        - **Scaling Method:** MinMax scaling with domain bounds preservation
        - **Interpretability:** 100% transparent additive feature coefficients
        """)
        
    with col_gov2:
        st.markdown('<div class="section-header">📋 Credit Policy Decision Matrix</div>', unsafe_allow_html=True)
        policy_data = {
            'Tier': ['Tier 1 (Prime)', 'Tier 2 (Standard)', 'Tier 3 (Subprime)', 'Tier 4 (Decline)'],
            'Score Range': ['750 - 900', '650 - 749', '500 - 649', '300 - 499'],
            'Default Prob': ['< 2.5%', '2.5% - 8.0%', '8.0% - 25.0%', '> 25.0%'],
            'Sanction Limit': ['100% of Request', '90% - 100%', '60% - 75%', '0% (Declined)'],
            'Collateral': ['Optional', 'Standard', 'Mandatory', 'N/A']
        }
        st.table(pd.DataFrame(policy_data))

    st.markdown("---")
    st.markdown('<div class="section-header">⚖️ Global Feature Weights & Impact Ranking</div>', unsafe_allow_html=True)
    
    coef_df = pd.DataFrame({
        'Feature': [FEATURE_LABELS.get(f, f) for f in features],
        'Raw Feature Key': features,
        'Model Weight (\u03b2)': model.coef_[0]
    })
    coef_df['Impact Type'] = np.where(coef_df['Model Weight (\u03b2)'] > 0, 'Risk Factor (Increases Default)', 'Protective Factor (Lowers Default)')
    coef_df['Absolute Weight'] = coef_df['Model Weight (\u03b2)'].abs()
    coef_df = coef_df.sort_values(by='Absolute Weight', ascending=False).reset_index(drop=True)
    
    col_w1, col_w2 = st.columns([1.6, 1.4])
    with col_w1:
        fig_weights = px.bar(
            coef_df,
            x='Model Weight (\u03b2)',
            y='Feature',
            orientation='h',
            color='Impact Type',
            color_discrete_map={
                'Protective Factor (Lowers Default)': '#10B981',
                'Risk Factor (Increases Default)': '#EF4444'
            },
            title="<b>Feature Coefficients in Logistic Risk Model</b>"
        )
        fig_weights.update_layout(
            margin=dict(l=10, r=10, t=40, b=10),
            height=360,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color='#cbd5e1')
        )
        st.plotly_chart(fig_weights, use_container_width=True)
        
    with col_w2:
        st.dataframe(
            coef_df[['Feature', 'Model Weight (\u03b2)', 'Impact Type']],
            use_container_width=True,
            height=360
        )

# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.markdown("---")
st.markdown("""
<div style="text-align: center; font-size: 0.8rem; color: #64748b; padding: 10px 0 20px 0;">
    Lauki Finance Intelligent Credit Risk Engine &copy; 2026 • Enterprise Risk & Underwriting Analytics Platform
</div>
""", unsafe_allow_html=True)
