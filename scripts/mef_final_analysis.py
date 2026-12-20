import pandas as pd,numpy as np,zipfile,json,hashlib,pathlib
from sklearn.metrics import roc_auc_score
import sys
base=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
files=['MEF_OFFICIAL_FINAL_RESULTS_UPLOAD.zip','zam_results_core_1e73038.zip','photo_mef_common_eval_RESULTS_UPLOAD.zip']; z=[zipfile.ZipFile(base/f) for f in files]; assert all(x.testzip() is None for x in z)
def read(i,s): return pd.read_csv(z[i].open(next(n for n in z[i].namelist() if n.endswith(s))))
a=read(0,'test_eval/per_image.csv'); b=read(1,'all4_eval_top01/per_image.csv'); v=read(0,'val_eval/per_image.csv'); w=read(1,'val_eval_top01/per_image.csv'); photo=read(2,'per_image.csv')
for d,n in [(a,6618),(b,6618),(v,1014),(w,1014)]:
 assert not d.duplicated(['model','id']).any(); assert (d.groupby('model').size()==n).all()
for x,y in [(a,b),(v,w)]:
 cols=['id','source_id','label','dataset','condition','control_id','control_population','mask_area_pct','image_sha256']; ref=y[y.model==y.model.iloc[0]][cols].sort_values('id').reset_index(drop=True)
 for _,g in x.groupby('model'): pd.testing.assert_frame_equal(g[cols].sort_values('id').reset_index(drop=True),ref,check_dtype=False)
d=pd.concat([a,b]); d.groupby(['model','condition']).agg(n_localized=('pixel_f1','count'),f1=('pixel_f1','mean'),iou=('pixel_iou','mean')).to_csv(out/'official_localization.csv'); d.groupby(['model','condition','dataset']).agg(n_localized=('pixel_f1','count'),f1=('pixel_f1','mean'),iou=('pixel_iou','mean')).to_csv(out/'official_by_dataset.csv'); photo.groupby(['model','condition']).pixel_f1.agg(['count','mean']).to_csv(out/'photo_development.csv')
print(v.control_population.value_counts()); print(v[v.label==0].groupby('control_population').control_id.nunique())
# paired source bootstrap, equal seed average per sample
rng=np.random.default_rng(42); rows=[]
for condition,g in d[d.pixel_f1.notna()].groupby('condition'):
 p=g.pivot(index=['source_id','id'],columns='model',values='pixel_f1'); p['G0_mean']=p[['G0_seed42','G0_seed43']].mean(axis=1); p['G5_mean']=p[['G5_seed42','G5_seed43']].mean(axis=1)
 for arm in ['G0_mean','G5_mean']:
  for rival in ['moc2c_satguard_1_2545','moc2b_bgsrm','trufor','dtd','adcdnet']+(['G0_mean'] if arm=='G5_mean' else []):
   delta=p[arm]-p[rival]; q=delta.groupby(level=0).agg(['sum','count']); ix=rng.integers(0,len(q),(10000,len(q))); boot=q['sum'].to_numpy()[ix].sum(1)/q['count'].to_numpy()[ix].sum(1); lo,hi=np.quantile(boot,[.025,.975]); rows.append([condition,arm,rival,len(delta),len(q),delta.mean(),lo,hi])
pd.DataFrame(rows,columns=['condition','model','reference','n_images','n_sources','delta_f1','ci_low','ci_high']).to_csv(out/'paired_source_bootstrap.csv',index=False)
# calibration with observed thresholds and nextafter to handle ties; no threshold above 1 allowed
rows=[]
for model,g in pd.concat([v,w]).groupby('model'):
 for pop in ['full','crop']:
  clean=g[(g.label==0)&g.control_population.str.contains(pop,case=False,na=False)].drop_duplicates(['source_id','control_id']); scores=clean.image_score.to_numpy(); assert len(scores) in [159,200],(pop,len(scores)); pos=g[g.label==1].image_score.to_numpy(); candidates=np.unique(np.r_[0,1,scores,np.nextafter(scores,np.inf)]); feasible=[t for t in candidates if t<=1 and np.mean(scores>=t)<=.05]; t=min(feasible) if feasible else np.nan
  for cond,h in d[d.model==model].groupby('condition'):
   c=h[(h.label==0)&h.control_population.str.contains(pop,case=False,na=False)].drop_duplicates(['source_id','control_id']); f=h[h.label==1]; rows.append([model,pop,cond,t,len(scores),np.mean(scores>=t) if feasible else np.nan,np.mean(pos>=t) if feasible else np.nan,len(c),len(f),np.mean(c.image_score>=t) if feasible and len(c) else np.nan,np.mean(f.image_score>=t) if feasible else np.nan])
pd.DataFrame(rows,columns=['model','population','condition','threshold','n_val_controls','val_fpr','val_recall','n_test_controls','n_test_positive','test_fpr','test_recall']).to_csv(out/'calibration.csv',index=False)
(out/'source_hashes.json').write_text(json.dumps({f:hashlib.sha256((base/f).read_bytes()).hexdigest() for f in files},indent=2))
for s in ['test_eval/paired_diffs.csv']:
 (out/s.replace('/','_')).write_bytes(z[0].read(next(n for n in z[0].namelist() if n.endswith(s))))
