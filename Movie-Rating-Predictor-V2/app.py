import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from movie_predictor_v2 import build, predict, metrics, FEATURES, CATEGORICAL_FEATURES, BASE
st.set_page_config(page_title='Movie Rating Predictor V2',page_icon='🎬',layout='wide')
@st.cache_resource(show_spinner='Training model once for this session…')
def load(): return build()
model,train,test,holdout,fresh,fresh_results,summary=load()
st.title('🎬 Movie Rating Predictor V2')
st.caption('Random Forest regression · Historical IMDb dataset · Estimated score, not a guaranteed rating')
a,b,c,d=st.tabs(['Individual prediction','Batch CSV','Evaluation','How it works'])
with a:
    st.subheader('Predict a movie')
    example=st.selectbox('Load an independent example', ['Custom movie']+list(fresh.name),key='example')
    row=fresh[fresh.name==example].iloc[0] if example!='Custom movie' else None
    defaults={'genre':'Drama','director':'Christopher Nolan','writer':'Christopher Nolan','star':'Leonardo DiCaprio','rating':'PG-13','country':'United States','year':2023,'runtime':145}
    with st.container():
        cols=st.columns(2); values={}
        for i,k in enumerate(FEATURES):
            v=row[k] if row is not None and pd.notna(row[k]) else defaults[k]
            with cols[i%2]:
                if k in CATEGORICAL_FEATURES:
                    options=sorted(set(train[k].dropna().astype(str))|{str(v)})
                    custom_option = '+ Add new value'
                    choice = st.selectbox(k.title(), options + [custom_option], index=options.index(str(v)), key=f'{example}_{k}_select')
                    if choice == custom_option:
                        values[k] = st.text_input(f'Enter custom {k}', key=f'{example}_{k}_custom').strip()
                    else:
                        values[k] = choice
                else: values[k]=st.number_input(k.title(),min_value=1888 if k=='year' else 1,max_value=2100 if k=='year' else 1440,value=int(v),key=f'{example}_{k}_number')
        submitted=st.button('Predict rating',type='primary')
    if submitted:
        try:
            out=predict(model,pd.DataFrame([values]),train).iloc[0]
            st.metric('Predicted IMDb-style score',f'{out.predicted_score:.2f} / 10')
            if row is not None and all(str(values[k])==str(row[k]) or (k in ['year','runtime'] and float(values[k])==float(row[k])) for k in FEATURES): st.write(f'Historical actual score: {row.score:.1f} · Absolute error: {abs(row.score-out.predicted_score):.2f}')
            if out.unseen_fields: st.warning('Unseen categories: '+out.unseen_fields)
            if out.missing_fields: st.warning('Imputed fields: '+out.missing_fields)
            if out.outside_training_range: st.warning('Year or runtime outside training range.')
        except ValueError as e: st.error(str(e))
with b:
    st.subheader('Batch prediction')
    upload=st.file_uploader('Upload CSV',type=['csv'])
    st.download_button('Download independent sample CSV',fresh[['name',*FEATURES,'score']].to_csv(index=False),'unseen_movies.csv')
    sample=st.checkbox('Use independent sample movies',value=True)
    if st.button('Run batch prediction'):
        try:
            data=pd.read_csv(upload) if upload else fresh[['name',*FEATURES,'score']] if sample else None
            if data is None: st.error('Upload a CSV or select the sample.')
            else:
                out=predict(model,data,train); st.session_state['batch_result']=out
        except Exception as e: st.error(str(e))
    if 'batch_result' in st.session_state:
        out=st.session_state['batch_result']; st.write(f'{len(out)} predictions'); st.dataframe(out,use_container_width=True)
        if 'actual_score' in out:
            st.write('Batch metrics (not necessarily independent)',metrics(out))
        if 'training_movie' in out and out.training_movie.any(): st.warning('Some titles and years match training records; batch metrics are not independent.')
        st.download_button('Download results',out.to_csv(index=False),'batch_results.csv')
with c:
    st.subheader('Actual independent evaluation')
    m=metrics(holdout); cols=st.columns(4)
    for col,label,val in zip(cols,['Test movies','MAE','Within 1 point','R²'],[len(holdout),f'{m["MAE"]:.3f}',f'{m["within_1_pct"]:.1f}%',f'{m["R2"]:.3f}']): col.metric(label,val)
    st.dataframe(summary,use_container_width=True)
    fig,ax=plt.subplots(); ax.scatter(holdout.actual_score,holdout.predicted_score,alpha=.25,s=12); ax.plot([0,10],[0,10],'--'); ax.set(xlabel='Actual score',ylabel='Predicted score',xlim=(0,10),ylim=(0,10)); st.pyplot(fig); plt.close(fig)
    st.subheader("Most Accurate Predictions")
    st.dataframe(
        holdout.nsmallest(10, "error")[["name", "genre", "actual_score", "predicted_score", "error"]],
        use_container_width=True
    )
    st.subheader("Largest Prediction Errors")
    st.dataframe(
        holdout.nlargest(10, "error")[["name", "genre", "actual_score", "predicted_score", "error"]],
        use_container_width=True
    )
    st.write('Challenge categories'); st.dataframe(pd.read_csv(BASE/'results/challenge_summary.csv'))
    st.download_button('Download holdout results',holdout.to_csv(index=False),'holdout_results.csv')
with d:
    st.write('Eight inputs → missing-value imputation → one-hot encoding → 40 decision trees → average prediction.')
    st.write(f'{len(train)} training movies; {len(test)} held-out movies; {len(fresh)} additional movies excluded from V1 training. The same model is used for evaluation and predictions.')
    st.warning('Historical data ends in 2020. Unseen categories, extreme ratings and newer movies may be difficult to predict. A prediction is not a measure of certainty.')
