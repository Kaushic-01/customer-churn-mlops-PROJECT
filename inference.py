"""Shared, validated inference for the notebook and Streamlit."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from generate_data import FEATURES, NUM, CAT
ROOT=Path(__file__).resolve().parent
BOUNDS={'Tenure_months':(0,120),'Monthly_charge':(0,3000),'Support_calls':(0,50),'Late_payments':(0,30),'Data_usage_GB':(0,2000),'Satisfaction':(1,5),'Service_interruptions':(0,50)}
CATEGORIES={'Contract':['Monthly','Annual','Two-year'],'Internet_type':['Fiber','DSL','Mobile'],'Auto_pay':['Yes','No']}
INTEGER=['Tenure_months','Support_calls','Late_payments','Satisfaction','Service_interruptions']
def load_bundle(): return joblib.load(ROOT/'artifacts/churn_model.joblib')
def validate(df):
    missing=set(FEATURES)-set(df.columns)
    if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    if df.empty: raise ValueError('No customer rows supplied.')
    if 'Customer_ID' in df and (df.Customer_ID.isna().any() or df.Customer_ID.astype(str).duplicated().any()): raise ValueError('Customer IDs must be nonempty and unique.')
    x=df[FEATURES].copy()
    for c in NUM:
        x[c]=pd.to_numeric(x[c],errors='coerce'); lo,hi=BOUNDS[c]
        bad=x[c].isna()|~np.isfinite(x[c])|~x[c].between(lo,hi)
        if c in INTEGER: bad|=(x[c]%1!=0)
        if bad.any(): raise ValueError(f'{c}: invalid values; expected {lo} to {hi}.')
    for c in CAT:
        if not x[c].isin(CATEGORIES[c]).all(): raise ValueError(f'{c}: allowed values {CATEGORIES[c]}')
    return x

def action(row):
    if row.Risk_band=='Low': return 'Routine engagement'
    if row.Service_interruptions>=3 or row.Support_calls>=4: return 'Proactive technical support'
    if row.Late_payments>=2: return 'Offer payment assistance'
    if row.Satisfaction<=2: return 'Service recovery call'
    if row.Contract=='Monthly': return 'Review suitable contract options'
    return 'Personalized retention check-in'

def score_customers(df,bundle):
    x=validate(df); model=bundle['model']; t=bundle['threshold']
    p=model.predict_proba(x)[:,list(model.classes_).index(1)]
    out=x.copy(); out.insert(0,'Customer_ID',df['Customer_ID'].astype(str).to_numpy() if 'Customer_ID' in df else [f'ROW-{i+1}' for i in range(len(df))])
    out['Churn_score']=p; out['Risk_band']=np.where(p>=t,'High',np.where(p>=t/2,'Medium','Low')); out['Predicted_churn']=(p>=t).astype(int)
    out['Recommended_action']=out.apply(action,axis=1)
    return out.sort_values('Churn_score',ascending=False).reset_index(drop=True)
