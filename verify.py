"""Veri hazırlama ve kaydedilen sonuçlara yönelik doğrulama kontrolleri."""
import json
import numpy as np
import pandas as pd
import torch
from common import ROOT,load_raw, prepare,seed_all
from cnn import CNN
from lstm import LSTM
from gru import GRU
from hybrid_attention import HybridAttention
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
seed_all()
splits,sc,meta=prepare()
raw=load_raw()
assert meta['samples']=={'train':23417,'val':8558,'test':8491}
assert len(meta['features'])==15
for name,(x,y,ts) in splits.items():
    assert x.shape==(len(y),24,15) and np.isfinite(x).all()
    assert np.isfinite(y).all() and raw.loc[ts,'pm2.5'].notna().all()
    np.testing.assert_allclose(sc.inverse_transform(y.reshape(-1,1)).ravel(),raw.loc[ts,'pm2.5'],rtol=1e-5,atol=1e-4)
assert splits['train'][2].year.max()==2012
assert np.all(splits['val'][2].year==2013)
assert np.all(splits['test'][2].year==2014)
assert np.isclose(sc.mean_[0],raw.loc[raw.index.year<=2012,'pm2.5'].mean())
for name,model_cls in [('CNN',CNN),('LSTM',LSTM),('GRU',GRU),('Hybrid',HybridAttention)]:
    model=model_cls(15).eval()
    with torch.no_grad(): y=model(torch.zeros(8,24,15))
    assert y.shape==(8,) and torch.isfinite(y).all()
    if name=='Hybrid': torch.testing.assert_close(model.attention_weights.sum(dim=1),torch.ones(8))
    path=ROOT/'results'/f'{name}_metrics.json'
    if not path.exists():
        print(name,'mimari doğrulandı, eğitim sonucu henüz yok'); continue
    m=json.loads(path.read_text())
    p=pd.read_csv(ROOT/'results'/f'{name}_predictions.csv',parse_dates=['timestamp'])
    assert p.timestamp.tolist()==splits['test'][2].tolist()
    np.testing.assert_array_equal(p.actual,raw.loc[splits['test'][2],'pm2.5'])
    assert (p.predicted>=0).all()
    assert np.allclose(p.predicted,np.maximum(p.predicted_raw,0))
    assert int((p.predicted_raw<0).sum())==m['prediction_negative_count']
    assert np.isclose(p.predicted_raw.min(),m['prediction_min_raw'],atol=1e-4)
    assert np.isclose(m['R2'],r2_score(p.actual,p.predicted),atol=1e-6)
    assert np.isclose(m['MAE'],mean_absolute_error(p.actual,p.predicted),atol=1e-6)
    assert np.isclose(m['RMSE'],np.sqrt(mean_squared_error(p.actual,p.predicted)),atol=1e-6)
    valid=p.actual!=0
    assert np.isclose(m['MAPE'],np.mean(np.abs((p.actual[valid]-p.predicted[valid])/p.actual[valid]))*100,atol=1e-6)
    history=pd.read_csv(ROOT/'results'/f'{name}_history.csv')
    assert int(history.loc[history.val_loss.idxmin(),'epoch'])==m['best_epoch']
    assert np.isclose(history.val_loss.min(),m['best_val_loss'])
    print(name,'tüm doğrulamalar başarılı')
baseline=pd.read_csv(ROOT/'results'/'Persistence_predictions.csv',parse_dates=['timestamp'])
bm=json.loads((ROOT/'results'/'Persistence_metrics.json').read_text())
assert baseline.timestamp.tolist()==splits['test'][2].tolist()
np.testing.assert_array_equal(baseline.actual,raw.loc[splits['test'][2],'pm2.5'])
assert (baseline.predicted>=0).all()
assert np.isclose(bm['RMSE'],np.sqrt(mean_squared_error(baseline.actual,baseline.predicted)))
X=splits['test'][0]
lag=X[:,-1,meta['features'].index('PM25_history')]*meta['input_scale'][0]+meta['input_mean'][0]
np.testing.assert_allclose(baseline.predicted,lag,atol=1e-4,rtol=1e-5)
assert bm['RMSE']>json.loads((ROOT/'results'/'LSTM_metrics.json').read_text())['RMSE']
print('Baseline, fiziksel alt sınır ve model metrikleri doğrulandı.')
