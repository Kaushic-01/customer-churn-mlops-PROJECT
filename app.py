"""Churn intelligence demo. Run: python -m streamlit run app.py"""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from inference import load_bundle, score_customers, BOUNDS, CATEGORIES, INTEGER
from generate_data import FEATURES, NUM, CAT
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Churn Intelligence',page_icon='📊',layout='wide')
@st.cache_resource
def model_bundle(): return load_bundle()
@st.cache_data
def report(name): return pd.read_csv(ROOT/'reports'/f'{name}.csv')
try:
    bundle=model_bundle(); meta=json.loads((ROOT/'reports/summary.json').read_text())
except Exception as exc:
    st.error(f'Could not load project artifacts: {exc}. Run python train_model.py locally, then commit artifacts and reports.'); st.stop()
t=bundle['threshold']; test=report('test_metrics'); final=test.iloc[1]
st.title('Customer Churn Intelligence')
st.caption('Telecom retention | Synthetic teaching data | Model scores are not guaranteed calibrated probabilities.')
st.sidebar.header('Decision policy'); st.sidebar.write(f"Selected model: **{bundle['model_name']}**"); st.sidebar.metric('Outreach threshold',f'{t:.2f}'); st.sidebar.write('High: score ≥ threshold. Medium: score ≥ half the threshold but below threshold. Low: below half. Medium/low bands are illustrative rules.')
st.sidebar.warning('Demo only. Do not upload real customer data or personally identifying information to a public app.')
overview,single,batch,performance=st.tabs(['Portfolio overview','Single customer','Batch scoring','Model performance'])
with overview:
    risk=report('customer_risk'); high=risk[risk.Risk_band=='High']; cols=st.columns(4)
    cols[0].metric('Active customers',len(risk)); cols[1].metric('High risk',len(high)); cols[2].metric('High-risk share',f'{len(high)/len(risk):.1%}'); cols[3].metric('High-risk monthly billing',f"INR {high.Monthly_charge.sum():,.0f}")
    st.caption('Billing is exposure, not an estimate of expected loss or retention savings.')
    a,b=st.columns(2)
    a.subheader('Risk distribution'); a.bar_chart(risk.Risk_band.value_counts().reindex(['High','Medium','Low'],fill_value=0))
    b.subheader('High-risk outreach actions'); b.bar_chart(high.Recommended_action.value_counts()) if len(high) else b.info('No high-risk customers.')
    st.subheader('Priority queue'); capacity=st.slider('Maximum outreach contacts',1,len(risk),min(50,len(risk))); queue=high.head(capacity)
    st.dataframe(queue[['Customer_ID','Churn_score','Risk_band','Monthly_charge','Recommended_action']],hide_index=True,use_container_width=True)
    st.download_button('Download outreach queue',queue.to_csv(index=False),'priority_queue.csv','text/csv')
    st.info('Start with technical service recovery and payment support where relevant. Test interventions in a randomized pilot before scaling.')
with single:
    st.subheader('Predict risk for one customer'); st.caption('Enter recent pre-outcome attributes. Inputs outside the synthetic training distribution may be unreliable.')
    defaults={'Tenure_months':12,'Monthly_charge':850.,'Support_calls':4,'Late_payments':2,'Data_usage_GB':80.,'Satisfaction':2,'Service_interruptions':3}
    with st.form('single_form'):
        c1,c2=st.columns(2); values={}
        for i,k in enumerate(NUM):
            lo,hi=BOUNDS[k]; typ=int if k in INTEGER else float
            values[k]=(c1 if i%2==0 else c2).number_input(k.replace('_',' '),min_value=typ(lo),max_value=typ(hi),value=typ(defaults[k]),step=typ(1))
        for i,k in enumerate(CAT): values[k]=(c1 if i%2==0 else c2).selectbox(k.replace('_',' '),CATEGORIES[k])
        submitted=st.form_submit_button('Score customer')
    if submitted:
        row=score_customers(pd.DataFrame([values]),bundle).iloc[0]; a,b,c=st.columns(3)
        a.metric('Churn score',f'{row.Churn_score:.1%}'); b.metric('Risk band',row.Risk_band); c.metric('Outreach flag','Contact' if row.Predicted_churn else 'Not flagged')
        st.progress(float(row.Churn_score)); st.write('**Recommended action:** '+row.Recommended_action)
with batch:
    st.subheader('Score a customer list'); st.write('Upload a synthetic CSV with the required feature columns. Customer_ID is optional and must be unique if supplied.')
    st.download_button('Download sample input CSV',(ROOT/'data/active_customers.csv').read_bytes(),'active_customers.csv','text/csv')
    uploaded=st.file_uploader('Upload CSV',type=['csv']); use_sample=st.checkbox('Use bundled sample dataset',value=True)
    if uploaded is not None or use_sample:
        try:
            df=pd.read_csv(uploaded if uploaded is not None else ROOT/'data/active_customers.csv')
            if len(df)>10000: raise ValueError('Demo limit: 10,000 rows.')
            scored=score_customers(df,bundle); st.metric('Flagged for outreach',int(scored.Predicted_churn.sum())); st.dataframe(scored,hide_index=True,use_container_width=True)
            st.download_button('Download scored customers',scored.to_csv(index=False),'scored_customers.csv','text/csv')
        except (ValueError,TypeError,KeyError,pd.errors.ParserError) as exc: st.error(str(exc))
with performance:
    st.subheader('Held-out evaluation'); a,b,c=st.columns(3); a.metric('Average precision',f'{final.AP:.3f}'); b.metric('ROC-AUC',f'{final.ROC_AUC:.3f}'); c.metric('Recall at chosen threshold',f'{final.Recall:.1%}')
    st.dataframe(test.round(3),hide_index=True,use_container_width=True)
    if final.Cost_INR > test.iloc[0].Cost_INR:
        st.warning('The validation-selected threshold increased error cost on the unseen test set. It is retained for teaching; do not approve this policy for real deployment without fresh validation.')
    a,b=st.columns(2)
    for col,(_,r) in zip([a,b],test.iterrows()):
        col.markdown(f"**Confusion matrix — {r.Threshold:.2f}**")
        col.dataframe(pd.DataFrame([[int(r.TN),int(r.FP)],[int(r.FN),int(r.TP)]],index=['Actual stay','Actual churn'],columns=['Predicted stay','Predicted churn']))
    st.subheader('Validation threshold search')
    st.line_chart(report('threshold_validation').set_index('Threshold')['Cost_INR'])
    st.write(f"Illustrative costs: missed churner INR {meta['fn_cost']:,}; unnecessary contact INR {meta['fp_cost']:,}. Not realized business savings.")
    costs=pd.Series({'No contact':meta['no_contact_cost'],'Contact all':meta['all_contact_cost'],'Default 0.50':test.iloc[0].Cost_INR,'Optimized':final.Cost_INR},name='Cost (INR)'); st.bar_chart(costs)
    a,b=st.columns(2); a.subheader('ROC curve'); a.line_chart(report('roc').set_index('FPR')['TPR']); b.subheader('Precision–recall curve'); b.line_chart(report('pr').sort_values('Recall').set_index('Recall')['Precision'])
    st.subheader('Training CV model comparison'); comp=report('model_comparison'); st.dataframe(comp.round(4),hide_index=True); st.bar_chart(comp.set_index('Model')['CV_AP'])
    st.subheader('Validation permutation importance'); st.bar_chart(report('feature_importance').set_index('Feature')['AP_decrease']); st.caption('Predictive associations, not causal explanations.')
