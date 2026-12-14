"""Run after training. Tests inference contract and saved outputs, not browser UI."""
import pandas as pd
import numpy as np
from inference import load_bundle,score_customers,ROOT
b=load_bundle(); active=pd.read_csv(ROOT/'data/active_customers.csv'); risk=score_customers(active,b)
assert len(risk)==len(active) and risk.Churn_score.between(0,1).all()
assert np.array_equal(risk.Predicted_churn,(risk.Churn_score>=b['threshold']).astype(int))
expected=pd.read_csv(ROOT/'reports/customer_risk.csv'); assert np.allclose(risk.Churn_score,expected.Churn_score)
assert risk.Customer_ID.tolist()==expected.Customer_ID.tolist()
assert len(score_customers(active.iloc[:1],b))==1
for bad in [active.drop(columns='Contract'),active.assign(Satisfaction=9),active.assign(Contract='Unknown')]:
    try: score_customers(bad,b)
    except ValueError: pass
    else: raise AssertionError('Bad input accepted')
print('PASS: bundle, single prediction, batch scoring, threshold, report consistency and input validation.')
