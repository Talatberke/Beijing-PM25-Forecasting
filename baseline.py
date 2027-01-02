"""Eğitim gerektirmeyen son gözlem (persistence) karşılaştırması."""
import json
import pandas as pd
from common import ROOT, prepare, load_raw, score_predictions

def evaluate_persistence():
    splits, scaler, meta = prepare()
    x, _, times = splits['test']
    j = meta['features'].index('PM25_history')
    # X[:, -1] hedef t'den bir saat önceki (t-1) gözlemdir.
    raw = x[:, -1, j].astype('float64') * meta['input_scale'][j] + meta['input_mean'][j]
    actual = load_raw().loc[times, 'pm2.5'].to_numpy(dtype=float)
    score, predicted = score_predictions(actual, raw, float(scaler.scale_[0]))
    result = {'model':'Persistence', **score}
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    pd.DataFrame({'timestamp':times,'actual':actual,'predicted':predicted,
                  'predicted_raw':raw}).to_csv(out/'Persistence_predictions.csv',index=False)
    (out/'Persistence_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result,flush=True)
    return result

if __name__ == '__main__':
    evaluate_persistence()
