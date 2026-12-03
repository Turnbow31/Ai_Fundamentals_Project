from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from movie_predictor_v1 import create_model, FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES
BASE = Path(__file__).resolve().parent

def prepare(data):
    missing = set(FEATURES)-set(data.columns)
    if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    x = data[FEATURES].copy()
    for c in NUMERIC_FEATURES:
        raw=x[c]; x[c]=pd.to_numeric(raw,errors='coerce')
        bad=(raw.notna() & x[c].isna()) | (x[c].notna() & (~np.isfinite(x[c]) | (x[c] % 1 != 0)))
        bad |= x[c].notna() & ((x[c]< (1888 if c=='year' else 1)) | (x[c] > (2100 if c=='year' else 1440)))
        if bad.any(): raise ValueError(f'Invalid {c} at CSV rows: '+', '.join(str(i+2) for i in np.flatnonzero(bad)[:10]))
    for c in CATEGORICAL_FEATURES:
        x[c]=x[c].map(lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else np.nan)
    x['country']=x['country'].replace({'USA':'United States','US':'United States','UK':'United Kingdom'})
    return x

def predict(model, data, train):
    if data.empty: raise ValueError('No movie records supplied.')
    x=prepare(data)
    out=data.copy(); out['predicted_score']=model.predict(x)
    known={c:set(train[c].dropna()) for c in CATEGORICAL_FEATURES}
    out['unseen_fields']=['; '.join(c for c in CATEGORICAL_FEATURES if pd.notna(row[c]) and row[c] not in known[c]) for _,row in x.iterrows()]
    out['missing_fields']=x.isna().apply(lambda r:'; '.join(r.index[r]),axis=1)
    out['outside_training_range']=((x.year<train.year.min()) | (x.year>train.year.max()) | (x.runtime<train.runtime.min()) | (x.runtime>train.runtime.max()))
    if 'name' in data:
        keys=set(zip(train.name.str.casefold(),train.year)); out['training_movie']=[(str(n).casefold(),y) in keys for n,y in zip(data.name,x.year)]
    if 'score' in data:
        out['actual_score']=pd.to_numeric(data.score,errors='coerce').where(lambda s:s.between(0,10)); out['error']=(out.actual_score-out.predicted_score).abs()
    return out

def metrics(out):
    d=out.dropna(subset=['actual_score','predicted_score']); e=d.error
    if d.empty: return {}
    return {'count':len(d),'MAE':float(e.mean()),'RMSE':float(np.sqrt(mean_squared_error(d.actual_score,d.predicted_score))),'R2':float(r2_score(d.actual_score,d.predicted_score)) if len(d)>1 and d.actual_score.nunique()>1 else None,'within_0.5_pct':float((e<=.5).mean()*100),'within_1_pct':float((e<=1).mean()*100),'max_error':float(e.max())}

def build():
    data=pd.read_csv(BASE/'movies_v1_training.csv').dropna(subset=['score']).reset_index(drop=True)
    train,test=train_test_split(data,test_size=.2,random_state=310)
    model=create_model(); model.fit(prepare(train),train.score)
    result=predict(model,test,train)
    raw=pd.read_csv(BASE/'movies.csv').dropna(subset=['score'])
    keys=set(zip(data.name,data.year)); fresh=raw.loc[[(n,y) not in keys for n,y in zip(raw.name,raw.year)]].copy()
    fresh_result=predict(model,fresh,train)
    baseline=result.copy(); baseline['predicted_score']=train.score.mean(); baseline['error']=(baseline.actual_score-baseline.predicted_score).abs()
    summary=pd.DataFrame([{'set':'Holdout Random Forest',**metrics(result)},{'set':'Holdout mean baseline',**metrics(baseline)},{'set':'Original dataset excluded movies',**metrics(fresh_result)}])
    return model,train,test,result,fresh,fresh_result,summary

def export(bundle):
    model,train,test,result,fresh,fresh_result,summary=bundle
    (BASE/'results').mkdir(exist_ok=True); (BASE/'tests').mkdir(exist_ok=True)
    result.to_csv(BASE/'results/holdout_results.csv',index=False); fresh_result.to_csv(BASE/'results/excluded_results.csv',index=False); summary.to_csv(BASE/'results/evaluation_summary.csv',index=False)
    fresh[['name',*FEATURES,'score']].to_csv(BASE/'tests/unseen_movies.csv',index=False)
    cases=[]
    for label,mask in [('Typical',result.score.between(6,7)),('High score',result.score>=8.5),('Low score',result.score<=4),('Long runtime',result.runtime>=180),('Short runtime',result.runtime<80),('Unseen categories',result.unseen_fields!='')]:
        subset=result[mask].copy(); cases.append({'category':label,**metrics(subset)})
    pd.DataFrame(cases).to_csv(BASE/'results/challenge_summary.csv',index=False)
    return summary

if __name__=='__main__': print(export(build()).to_string(index=False))
