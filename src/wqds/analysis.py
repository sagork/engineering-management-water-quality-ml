from __future__ import annotations
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, ParameterGrid
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr, ks_2samp, wasserstein_distance
import shap
from .data import load_processed, temporal_split, stratified_cap, CLASS_ORDER
from .models import benchmark_models, make_pipeline, selected_lightgbm
from .metrics import classification_metrics, class_metrics, ordinal_metrics
from .calibration import expected_calibration_error, calibration_slope_intercept, lac_conformal_sets
from .plots import *
from .utils import ensure_dirs, write_json


def run_all(cfg):
    paths=ensure_dirs(cfg);seed=cfg["project"]["seed"];target=cfg["data"]["target_column"]
    phys=cfg["predictors"]["physicochemical"];ctx=cfg["predictors"]["contextual"];allf=phys+ctx
    df=load_processed(cfg);dev,val,test=temporal_split(df,cfg);train=stratified_cap(dev,target,cfg["training"]["max_training_rows"],seed)
    # basic tables
    splits={"Overall":df,"Development":dev,"Validation":val,"Temporal test":test};rows=[]
    for name,x in splits.items():
        vc=x[target].value_counts().reindex(CLASS_ORDER,fill_value=0)
        rows.append({"partition":name,"n":len(x),**{f"{c}_n":int(vc[c]) for c in CLASS_ORDER},**{f"{c}_pct":100*vc[c]/len(x) for c in CLASS_ORDER}})
    pd.DataFrame(rows).to_csv(paths["tables"]/"table_1_dataset_class_distribution.csv",index=False)
    # benchmark on validation
    bench=[]
    for name,mod in benchmark_models(seed).items():
        pipe=make_pipeline(mod,allf,phys);pipe.fit(train[allf],train[target]);pred=pipe.predict(val[allf]);pro=pipe.predict_proba(val[allf]) if hasattr(pipe,"predict_proba") else None
        z=classification_metrics(val[target],pred,pro,list(pipe.classes_) if pro is not None else None);z["model"]=name;bench.append(z)
    bench=pd.DataFrame(bench);bench.to_csv(paths["tables"]/"table_3_model_benchmark.csv",index=False);plot_benchmark(bench,paths["figures"]/"figure_5_model_benchmark.png")
    # leakage scenarios with LightGBM pipeline
    scenarios={"Full predictor model":allf,"Leakage-reduced model":cfg["predictors"]["leakage_reduced"],"Strict contextual model":ctx};sr=[]
    for name,ff in scenarios.items():
        pipe=make_pipeline(selected_lightgbm(seed),ff,phys);pipe.fit(train[ff],train[target]);pred=pipe.predict(test[ff]);pro=pipe.predict_proba(test[ff]);z=classification_metrics(test[target],pred,pro,list(pipe.classes_));z.update({"scenario":name,"predictor_count":len(ff)});sr.append(z)
    sr=pd.DataFrame(sr);sr.to_csv(paths["tables"]/"table_2_leakage_scenarios.csv",index=False);plot_scenarios(sr,paths["figures"]/"figure_4_leakage_scenarios.png")
    # final physicochemical model, selected without test feedback
    model=selected_lightgbm(seed);model.fit(train[phys],train[target]);vp=model.predict(val[phys]);vq=model.predict_proba(val[phys]);tp=model.predict(test[phys]);tq=model.predict_proba(test[phys]);classes=list(model.classes_)
    final=classification_metrics(test[target],tp,tq,classes);write_json(final,paths["tables"]/"final_test_metrics.json");class_metrics(test[target],tp,CLASS_ORDER).to_csv(paths["tables"]/"class_metrics.csv",index=False);write_json(ordinal_metrics(test[target],tp),paths["tables"]/"ordinal_metrics.json");plot_confusion(test[target],tp,paths["figures"]/"figure_6_confusion_matrix.png");joblib.dump(model,paths["models"]/"lightgbm.joblib")
    # calibration/conformal
    p_non=1-tq[:,classes.index("Low")];y_non=(test[target]!="Low").astype(int).to_numpy();ece,bins=expected_calibration_error(y_non,p_non);slope,intercept=calibration_slope_intercept(y_non,p_non);bins.to_csv(paths["tables"]/"calibration_bins.csv",index=False);plot_reliability(bins,paths["figures"]/"figure_8_reliability.png")
    qhat,sets=lac_conformal_sets(val[target].tolist(),vq,tq,classes,cfg["training"]["conformal_alpha"]);coverage=np.mean([y in s for y,s in zip(test[target],sets)]);sizes=np.array(list(map(len,sets)));write_json({"ece":ece,"slope":slope,"intercept":intercept,"qhat":qhat,"coverage":coverage,"mean_set_size":sizes.mean(),"singleton_rate":np.mean(sizes==1),"empty_rate":np.mean(sizes==0)},paths["tables"]/"calibration_conformal.json")
    # grouped spatial CV on development+validation only
    spatial=stratified_cap(pd.concat([dev,val]),target,cfg["training"]["spatial_max_rows"],seed);cv=GroupKFold(cfg["training"]["grouped_folds"]);gr=[]
    for fold,(a,b) in enumerate(cv.split(spatial[phys],spatial[target],spatial[cfg["data"]["area_column"]]),1):
        m=selected_lightgbm(seed+fold);m.fit(spatial.iloc[a][phys],spatial.iloc[a][target]);p=m.predict(spatial.iloc[b][phys]);q=m.predict_proba(spatial.iloc[b][phys]);z=classification_metrics(spatial.iloc[b][target],p,q,list(m.classes_));z.update({"fold":fold,"held_out_areas":spatial.iloc[b][cfg["data"]["area_column"]].nunique(),"test_n":len(b),"high_risk_sensitivity":class_metrics(spatial.iloc[b][target],p,CLASS_ORDER).set_index("class").loc["High","sensitivity"]});gr.append(z)
    pd.DataFrame(gr).to_csv(paths["tables"]/"grouped_spatial_validation.csv",index=False)
    # permutation and SHAP on validation only
    xs=val.sample(min(3000,len(val)),random_state=seed);pi=permutation_importance(model,xs[phys],xs[target],n_repeats=5,scoring="f1_macro",random_state=seed,n_jobs=-1);pd.DataFrame({"feature":phys,"importance":pi.importances_mean,"sd":pi.importances_std}).to_csv(paths["tables"]/"permutation_importance.csv",index=False)
    arr=np.asarray(shap.TreeExplainer(model).shap_values(xs[phys]));
    if arr.ndim!=3 or arr.shape[1]!=len(phys): raise RuntimeError(f"Unexpected SHAP shape: {arr.shape}")
    rec=[]
    for k,c in enumerate(classes):
        for j,f in enumerate(phys):rec.append(pd.DataFrame({"row_id":xs.index,"class":c,"feature":f,"feature_value":xs[f].values,"shap_value":arr[:,j,k]}))
    pd.concat(rec,ignore_index=True).to_csv(paths["predictions"]/"shap_beeswarm_database.csv",index=False)
    # monitoring packages, chosen by validation permutation ranking
    rank=pd.DataFrame({"feature":phys,"importance":pi.importances_mean}).sort_values("importance",ascending=False).feature.tolist();mo=[]
    for k in range(1,len(rank)+1):
        ff=rank[:k];m=selected_lightgbm(seed);m.fit(train[ff],train[target]);p=m.predict(val[ff]);z=classification_metrics(val[target],p);mo.append({"parameters":k,"package":" | ".join(ff),"burden":k/len(rank),"macro_f1":z["macro_f1"],"balanced_accuracy":z["balanced_accuracy"],"mcc":z["mcc"]})
    mo=pd.DataFrame(mo);mo["retention"]=mo.macro_f1/mo.loc[mo.parameters==len(rank),"macro_f1"].iloc[0];pareto=[]
    for _,r in mo.iterrows():pareto.append(not(((mo.burden<=r.burden)&(mo.macro_f1>=r.macro_f1)&((mo.burden<r.burden)|(mo.macro_f1>r.macro_f1))).any()))
    mo["pareto"]=pareto;mo.to_csv(paths["tables"]/"monitoring_packages.csv",index=False);plot_pareto(mo,paths["figures"]/"figure_12_monitoring_pareto.png")
    plot_class_distribution(df,target,paths["figures"]/"figure_1_class_distribution.png");plot_temporal(df,target,paths["figures"]/"figure_2_temporal_trends.png")
    pd.DataFrame({"true":test[target],"predicted":tp,"confidence":tq.max(1),"entropy":-np.sum(tq*np.log(np.clip(tq,1e-12,1)),axis=1)}).to_csv(paths["predictions"]/"temporal_test_predictions.csv",index=False)
    return final
