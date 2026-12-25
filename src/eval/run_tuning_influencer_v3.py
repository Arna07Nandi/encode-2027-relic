import argparse,json,sys
from datetime import datetime,timezone
from pathlib import Path
REPO_ROOT=Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:sys.path.insert(0,str(REPO_ROOT))
import numpy as np
from src.data.prepare_splits import load_creators
from src.eval.influencer_slice_metrics import compute_slice_metrics
from src.eval.run_tuning_influencer import (MAX_HISTORY_POSTS,MODEL_PARAMS,N_FOLDS,SEED,baseline_predictions,build_designs,chronologically_split_train,load_seen_posts,score_predictions,split_train_tuning,_fit_and_predict,_group_folds)
from src.features.influencer_features import (InfluencerTextVectorizer,build_history_index,build_texts)
from src.models.influencer_dropout import build_history_dropout_design
from src.models.influencer_intel import InfluencerIntelModel
def _creator_info(data_dir):
    info={}
    for row in load_creators(data_dir):
        cid=str(row.get("channel_id") or "").strip()
        if not cid:continue
        info[cid]={"domain":str(row.get("domain") or "unknown").strip() or "unknown","subscriber_band":str(row.get("subscriber_band") or "").strip() or "unknown"}
    return info

def _cv_dropout(fit_train,calib,history_index,text_vectorizer,eval_design,fold_of,seed=SEED):
    eval_creators=[row["channel_id"] for row in eval_design["meta"]]
    n_eval=len(eval_creators)
    y_pred=np.zeros(n_eval);y_low=np.zeros(n_eval);y_high=np.zeros(n_eval);predicted=np.zeros(n_eval,dtype=bool)
    for fold_index in range(N_FOLDS):
        held_out={cid for cid,fold in fold_of.items() if fold==fold_index}
        eval_mask=np.asarray([cid in held_out for cid in eval_creators],dtype=bool)
        if not eval_mask.any():continue
        fit_subset=[p for p in fit_train if p["channel_id"] not in held_out]
        cal_subset=[p for p in calib if p["channel_id"] not in held_out]
        if not fit_subset or not cal_subset:raise ValueError("empty fold")
        dropout=build_history_dropout_design(fit_subset,history_index,text_vectorizer,cqr_cal=cal_subset,seed=seed,dropout_ratio=0.30,cal_dropout_ratio=0.25)
        model=InfluencerIntelModel(mode="post",**MODEL_PARAMS)
        model.fit(dropout["X"],dropout["y"],dropout["cal_X"],dropout["cal_y"],n_allowed=dropout["cal_n_allowed"],volatility_ratio=dropout["cal_volatility_ratio"])
        fold_pred,fold_low,fold_high=model.predict(eval_design["X"][eval_mask],n_allowed=eval_design["n_allowed"][eval_mask],volatility_ratio=eval_design["volatility_ratio"][eval_mask])
        y_pred[eval_mask]=fold_pred;y_low[eval_mask]=fold_low;y_high[eval_mask]=fold_high;predicted[eval_mask]=True
    if not predicted.all():raise RuntimeError("x")
    return y_pred,y_low,y_high
def run_benchmark(data_dir="data",report_path="reports/tuning_influencer_v3.json"):
    posts,seen_ids,unseen_count,splits=load_seen_posts(data_dir)
    train,tuning,train_end=split_train_tuning(posts,splits)
    fit_train,calib=chronologically_split_train(train,train_end)
    history_index=build_history_index(history_by_creator={c:[p for p in train if p["channel_id"]==c] for c in {p["channel_id"] for p in train}})
    text_vectorizer=InfluencerTextVectorizer();text_vectorizer.fit(build_texts(fit_train+calib))
    fit_designs=build_designs(fit_train,history_index,text_vectorizer,include_plan=True)
    cal_designs=build_designs(calib,history_index,text_vectorizer,include_plan=True)
    tune_designs=build_designs(tuning,history_index,text_vectorizer,include_plan=True)
    fit_full=fit_designs[None]["post"];cal_full=cal_designs[None]["post"];tune_full=tune_designs[None]["post"];tune_cold=tune_designs[MAX_HISTORY_POSTS]["post"]
    y_true=tune_full["y"];creator_ids=[row["channel_id"] for row in tune_full["meta"]]
    base_pred,base_low,base_high,q10,q90,n_train_targets=baseline_predictions(y_true.size,fit_full,cal_full)
    baseline={"y_pred":base_pred,"y_low":base_low,"y_high":base_high}
    baseline_score=score_predictions(y_true,base_pred,base_low,base_high,creator_ids,baseline=None)
    baseline_score.update({"q10":float(q10),"q90":float(q90),"n_train_targets":int(n_train_targets)})
    dropout=build_history_dropout_design(fit_train,history_index,text_vectorizer,cqr_cal=calib,seed=SEED,dropout_ratio=0.30,cal_dropout_ratio=0.25)
    post_pred,post_low,post_high,_=_fit_and_predict("post",{"X":dropout["X"],"y":dropout["y"],"meta":dropout["meta"],"n_allowed":dropout["n_allowed"],"volatility_ratio":dropout["volatility_ratio"]},{"X":dropout["cal_X"],"y":dropout["cal_y"],"meta":dropout["cal_meta"],"n_allowed":dropout["cal_n_allowed"],"volatility_ratio":dropout["cal_volatility_ratio"]},tune_full)
    post_score=score_predictions(y_true,post_pred,post_low,post_high,creator_ids,baseline=baseline)
    fold_of=_group_folds(list(seen_ids))
    cv_full_pred,cv_full_low,cv_full_high=_cv_dropout(fit_train,calib,history_index,text_vectorizer,tune_full,fold_of)
    cv_full_score=score_predictions(y_true,cv_full_pred,cv_full_low,cv_full_high,creator_ids,baseline=baseline)
    cv_cold_pred,cv_cold_low,cv_cold_high=_cv_dropout(fit_train,calib,history_index,text_vectorizer,tune_cold,fold_of)
    cv_cold_score=score_predictions(y_true,cv_cold_pred,cv_cold_low,cv_cold_high,creator_ids,baseline=baseline)
    creator_info=_creator_info(data_dir)
    slice_post=compute_slice_metrics(tune_full["meta"],y_true,post_pred,post_low,post_high,creator_info=creator_info)
    slice_cold=compute_slice_metrics(tune_cold["meta"],y_true,cv_cold_pred,cv_cold_low,cv_cold_high,creator_info=creator_info)
    report={"benchmark":"tuning_influencer_v3","generated_utc":datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),"scope":{"excludes":["final_test","unseen_creator_ids"],"seen_creators":len(seen_ids),"unseen_creators":unseen_count,"eligible_tuning_posts":int(y_true.size),"eligible_tuning_creators":len(set(creator_ids))},"seed":SEED,"dropout_applied_in_cv":True,"baseline":baseline_score,"models":{"usual_result_baseline":baseline_score,"post_full_history_dropout":post_score,"unseen_5fold_full_history_dropout":cv_full_score,"unseen_5fold_3post_coldstart_dropout":cv_cold_score},"slices":{"post_full_history_dropout":slice_post,"unseen_5fold_3post_coldstart_dropout":slice_cold}}
    out=Path(report_path);out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,"w",encoding="utf-8") as handle:
        json.dump(report,handle,separators=(",",":"),sort_keys=False);handle.write("\n")
    return report
def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-dir",default="data");parser.add_argument("--output",default="reports/tuning_influencer_v3.json")
    args=parser.parse_args(argv)
    report=run_benchmark(args.data_dir,args.output)
    print(json.dumps({"post_full_history_dropout_mae":report["models"]["post_full_history_dropout"]["mae"],"unseen_5fold_3post_coldstart_dropout_mae":report["models"]["unseen_5fold_3post_coldstart_dropout"]["mae"]},separators=(",",":")))
    return 0
if __name__=="__main__":raise SystemExit(main())