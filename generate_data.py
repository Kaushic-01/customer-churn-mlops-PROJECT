"""Generate reproducible synthetic telecom customer snapshots."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
NUM=['Tenure_months','Monthly_charge','Support_calls','Late_payments','Data_usage_GB','Satisfaction','Service_interruptions']
CAT=['Contract','Internet_type','Auto_pay']; FEATURES=NUM+CAT

def simulate(n,seed,prefix,labeled=True):
    r=np.random.default_rng(seed)
    tenure=r.integers(1,73,n); contract=r.choice(['Monthly','Annual','Two-year'],n,p=[.55,.30,.15]); internet=r.choice(['Fiber','DSL','Mobile'],n,p=[.48,.30,.22]); autopay=r.choice(['Yes','No'],n,p=[.62,.38])
    charge=np.clip(r.normal(670,170,n)+130*(internet=='Fiber')-70*(contract!='Monthly'),250,1600).round(2)
    interruptions=np.minimum(r.poisson(1.4+.65*(internet=='DSL'),n),12); calls=np.minimum(r.poisson(.7+.5*interruptions,n),15); late=np.minimum(r.poisson(.25+.65*(autopay=='No'),n),8)
    satisfaction=np.clip(np.rint(r.normal(4.1-.36*interruptions-.16*calls,.8,n)),1,5).astype(int); usage=np.clip(r.gamma(3,30,n),1,600).round(1)
    df=pd.DataFrame(dict(Customer_ID=[f'{prefix}{i:05}' for i in range(1,n+1)],Tenure_months=tenure,Monthly_charge=charge,Support_calls=calls,Late_payments=late,Data_usage_GB=usage,Satisfaction=satisfaction,Service_interruptions=interruptions,Contract=contract,Internet_type=internet,Auto_pay=autopay))
    if labeled:
        z=-3.5+.9*(contract=='Monthly')-.018*tenure+.0018*(charge-650)+.21*calls+.37*late+.5*(3-satisfaction)+.18*interruptions+.6*((calls>=4)&(satisfaction<=2))+.4*(autopay=='No')+.25*(usage<25)
        df['Churn']=r.binomial(1,1/(1+np.exp(-z)))
        for col in ['Monthly_charge','Satisfaction','Internet_type']: df.loc[r.choice(n,size=n//100,replace=False),col]=np.nan
        df=pd.concat([df,df.sample(12,random_state=seed)],ignore_index=True)
    return df
if __name__=='__main__':
    (ROOT/'data').mkdir(exist_ok=True)
    simulate(3500,42,'H').to_csv(ROOT/'data/historical_customers.csv',index=False)
    simulate(500,100,'A',False).to_csv(ROOT/'data/active_customers.csv',index=False)
    print('Created both datasets.')
