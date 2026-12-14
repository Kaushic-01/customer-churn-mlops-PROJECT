"""Train, select and serialize once. Streamlit only performs inference."""
from pathlib import Path
import json,joblib
import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate,GridSearchCV,RandomizedSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier,RandomForestClassifier,AdaBoostClassifier,GradientBoostingClassifier,VotingClassifier,StackingClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,fbeta_score,roc_auc_score,average_precision_score,confusion_matrix,brier_score_loss,roc_curve,precision_recall_curve
from sklearn.inspection import permutation_importance
from generate_data import FEATURES,NUM,CAT
from inference import score_customers
ROOT=Path(__file__).resolve().parent; SEED=42; FP_COST=250; FN_COST=2500

def load_data():
    raw=pd.read_csv(ROOT/'data/historical_customers.csv'); df=raw.drop_duplicates().reset_index(drop=True)
    if df.Customer_ID.duplicated().any(): raise ValueError('Conflicting customer IDs')
    if not df.Churn.isin([0,1]).all(): raise ValueError('Invalid target')
    return raw,df

def split_data(df):
    X=df[FEATURES]; y=df.Churn
    X_dev,X_test,y_dev,y_test=train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
    X_train,X_val,y_train,y_val=train_test_split(X_dev,y_dev,test_size=.25,stratify=y_dev,random_state=SEED)
    return X_train,X_val,X_test,y_train,y_val,y_test

def preprocessor():
    return ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CAT)])
def pipe(model): return Pipeline([('prep',preprocessor()),('model',model)])
def candidates():
    lr=LogisticRegression(max_iter=1000,random_state=SEED); rf=RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=1); gb=GradientBoostingClassifier(random_state=SEED)
    base=lambda:[('lr',pipe(clone(lr))),('rf',pipe(clone(rf))),('gb',pipe(clone(gb)))]
    return {'Dummy':pipe(DummyClassifier(strategy='prior')),'Logistic regression':pipe(lr),'Decision tree':pipe(DecisionTreeClassifier(random_state=SEED)),'Bagging':pipe(BaggingClassifier(n_estimators=40,random_state=SEED,n_jobs=1)),'Random forest':pipe(rf),'AdaBoost':pipe(AdaBoostClassifier(random_state=SEED)),'Gradient boosting':pipe(gb),'Soft voting':VotingClassifier(base(),voting='soft'),'Stacking':StackingClassifier(base(),final_estimator=LogisticRegression(max_iter=1000),cv=StratifiedKFold(3,shuffle=True,random_state=SEED),n_jobs=1),'Weighted logistic':pipe(LogisticRegression(max_iter=1000,class_weight='balanced',random_state=SEED))}

def cv_compare(models,X,y,cv):
    rows=[]
    for name,m in models.items():
        s=cross_validate(m,X,y,cv=cv,scoring={'ap':'average_precision','roc':'roc_auc','recall':'recall','accuracy':'accuracy'},n_jobs=1)
        rows.append({'Model':name,'CV_AP':s['test_ap'].mean(),'CV_AP_SD':s['test_ap'].std(),'CV_ROC_AUC':s['test_roc'].mean(),'CV_Recall_05':s['test_recall'].mean(),'CV_Accuracy_05':s['test_accuracy'].mean()})
    return pd.DataFrame(rows).sort_values('CV_AP',ascending=False).reset_index(drop=True)

def tune(X,y,cv):
    grid=GridSearchCV(pipe(RandomForestClassifier(n_estimators=80,random_state=SEED,n_jobs=1)),{'model__max_depth':[4,8,None],'model__min_samples_leaf':[1,8],'model__class_weight':[None,'balanced']},scoring='average_precision',cv=cv,n_jobs=1,refit=True)
    rand=RandomizedSearchCV(pipe(GradientBoostingClassifier(random_state=SEED)),{'model__n_estimators':randint(60,121),'model__max_depth':[1,2,3],'model__learning_rate':[.03,.06,.1],'model__min_samples_leaf':[5,15,30]},n_iter=8,scoring='average_precision',cv=cv,random_state=SEED,n_jobs=1,refit=True)
    grid.fit(X,y); rand.fit(X,y); return grid,rand

def proba(model,X): return model.predict_proba(X)[:,list(model.classes_).index(1)]
def metrics(y,p,t):
    pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(Threshold=float(t),Accuracy=accuracy_score(y,pred),Precision=precision_score(y,pred,zero_division=0),Recall=recall_score(y,pred,zero_division=0),F1=f1_score(y,pred,zero_division=0),F2=fbeta_score(y,pred,beta=2,zero_division=0),ROC_AUC=roc_auc_score(y,p),AP=average_precision_score(y,p),Brier=brier_score_loss(y,p),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),Cost_INR=int(fp*FP_COST+fn*FN_COST))
def threshold_search(y,p):
    table=pd.DataFrame([metrics(y,p,t) for t in np.round(np.arange(.01,1,.01),2)])
    best=table.sort_values(['Cost_INR','Recall','Threshold'],ascending=[True,False,False]).iloc[0]
    return table,float(best.Threshold)
def save_results(df,comparison,grid,rand,model,name,t,threshold_table,y_test,p_test,X_val,y_val):
    (ROOT/'artifacts').mkdir(exist_ok=True); (ROOT/'reports').mkdir(exist_ok=True)
    bundle={'model':model,'threshold':t,'model_name':name,'features':FEATURES,'fp_cost':FP_COST,'fn_cost':FN_COST}
    joblib.dump(bundle,ROOT/'artifacts/churn_model.joblib',compress=3)
    test=pd.DataFrame([{'Policy':'Default 0.50',**metrics(y_test,p_test,.5)},{'Policy':'Optimized',**metrics(y_test,p_test,t)}])
    y=np.asarray(y_test); perm=permutation_importance(model,X_val,y_val,scoring='average_precision',n_repeats=4,random_state=SEED,n_jobs=1)
    importance=pd.DataFrame({'Feature':FEATURES,'AP_decrease':perm.importances_mean,'SD':perm.importances_std}).sort_values('AP_decrease',ascending=False)
    risk=score_customers(pd.read_csv(ROOT/'data/active_customers.csv'),bundle)
    for file,table in [('model_comparison',comparison),('test_metrics',test),('threshold_validation',threshold_table),('feature_importance',importance),('customer_risk',risk)]: table.to_csv(ROOT/f'reports/{file}.csv',index=False)
    fpr,tpr,_=roc_curve(y_test,p_test); precision,recall,_=precision_recall_curve(y_test,p_test)
    pd.DataFrame({'FPR':fpr,'TPR':tpr}).to_csv(ROOT/'reports/roc.csv',index=False); pd.DataFrame({'Recall':recall,'Precision':precision}).to_csv(ROOT/'reports/pr.csv',index=False)
    meta={'model_name':name,'threshold':t,'historical_rows':len(df),'historical_churn_rate':float(df.Churn.mean()),'test_prevalence':float(np.mean(y_test)),'test_rows':len(y_test),'no_contact_cost':int(y.sum()*FN_COST),'all_contact_cost':int((1-y).sum()*FP_COST),'grid_params':grid.best_params_,'random_params':rand.best_params_,'fp_cost':FP_COST,'fn_cost':FN_COST}
    (ROOT/'reports/summary.json').write_text(json.dumps(meta,indent=2,default=lambda v:v.item() if hasattr(v,'item') else str(v)))
    return test,importance,risk,meta

def train():
    raw,df=load_data(); Xtr,Xv,Xte,ytr,yv,yte=split_data(df)
    cv=StratifiedKFold(3,shuffle=True,random_state=SEED); models=candidates(); comparison=cv_compare(models,Xtr,ytr,cv)
    grid,rand=tune(Xtr,ytr,cv); tuned={'Tuned random forest':grid.best_estimator_,'Tuned gradient boosting':rand.best_estimator_}
    comparison=pd.concat([comparison,cv_compare(tuned,Xtr,ytr,cv)],ignore_index=True).sort_values('CV_AP',ascending=False).reset_index(drop=True)
    models.update(tuned); name=comparison.iloc[0].Model; model=clone(models[name]).fit(Xtr,ytr); tt,t=threshold_search(yv,proba(model,Xv)); p=proba(model,Xte)
    test,importance,risk,meta=save_results(df,comparison,grid,rand,model,name,t,tt,yte,p,Xv,yv)
    print(comparison.to_string(index=False)); print(test.to_string(index=False)); print('Saved:',name,t)
    return meta
if __name__=='__main__': train()
