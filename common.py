"""Ortak, sızıntısız veri hazırlama ve eğitim yordamları."""
from pathlib import Path
import argparse, copy, json, random, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'PRSA_data_2010.1.1-2014.12.31.csv'
SEED, WINDOW, BATCH, HIDDEN, DROPOUT, EPOCHS, PATIENCE, LR = 42,24,128,64,.2,50,7,.001
def load_raw():
    raw = pd.read_csv(DATA)
    raw.index = pd.to_datetime(raw[['year','month','day','hour']])
    raw.index.name = 'timestamp'
    assert raw.index.is_monotonic_increasing and not raw.index.has_duplicates
    assert (raw.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    return raw

def prepare():
    raw = load_raw()
    pm = raw['pm2.5']
    df = raw[['DEWP','TEMP','PRES','Iws','Is','Ir']].copy()
    df.insert(0,'PM25_history',pm.ffill(limit=3))
    for d in ['NE','NW','SE','cv']:
        df['wind_'+d] = (raw.cbwd==d).astype(float)
    hour = raw.index.hour
    season = (raw.index.dayofyear-1) / np.where(raw.index.is_leap_year,366,365)
    df['hour_sin'],df['hour_cos'] = np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24)
    df['season_sin'],df['season_cos'] = np.sin(2*np.pi*season),np.cos(2*np.pi*season)
    train_rows = raw.index.year <= 2012
    xsc = StandardScaler().fit(df.loc[train_rows].dropna())
    ysc = StandardScaler().fit(pm.loc[train_rows].dropna().to_numpy().reshape(-1,1))
    x = xsc.transform(df).astype('float32')
    ys = ysc.transform(pm.to_numpy().reshape(-1,1)).ravel().astype('float32')
    # Pencere t-24,...,t-1; hedef t. Hedefi doldurma yok.
    ix = np.arange(WINDOW,len(raw))
    windows = np.lib.stride_tricks.sliding_window_view(x,WINDOW,axis=0)[:-1].transpose(0,2,1)
    keep = np.isfinite(windows).all(axis=(1,2)) & np.isfinite(ys[ix])
    ix, windows = ix[keep], windows[keep].copy()
    times = raw.index[ix]
    groups = {'train':times.year<=2012,'val':times.year==2013,'test':times.year==2014}
    splits = {}
    for name, mask in groups.items():
        splits[name] = (windows[mask],ys[ix[mask]],times[mask])
    assert max(splits['train'][2]) < min(splits['val'][2]) < min(splits['test'][2])
    meta = {'features':list(df.columns),'samples':{k:len(v[1]) for k,v in splits.items()},
            'raw_rows':len(raw),'missing_targets':int(pm.isna().sum()),'window':WINDOW,
            'input_mean':xsc.mean_.tolist(),'input_scale':xsc.scale_.tolist(),
            'target_mean':float(ysc.mean_[0]),'target_scale':float(ysc.scale_[0]),
            'zero_test_targets':int((pm.loc[splits['test'][2]]==0).sum()),
            'first_target':{k:str(v[2][0]) for k,v in splits.items()},
            'last_target':{k:str(v[2][-1]) for k,v in splits.items()}}
    return splits,ysc,meta

def score_predictions(actual, raw_predictions, target_scale):
    """Ham ve fiziksel alt sınır uygulanmış tahminleri ayrı değerlendirme."""
    actual=np.asarray(actual,dtype=float).ravel()
    raw=np.asarray(raw_predictions,dtype=float).ravel()
    assert len(actual)==len(raw) and np.isfinite(actual).all() and np.isfinite(raw).all()
    clipped=np.maximum(raw,0.0)
    def calc(pred):
        valid=actual!=0
        mse=float(mean_squared_error(actual,pred))
        return {'R2':float(r2_score(actual,pred)),
                'MAE':float(mean_absolute_error(actual,pred)),
                'RMSE':float(np.sqrt(mse)),
                'MAPE':float(np.mean(np.abs((actual[valid]-pred[valid])/actual[valid]))*100),
                'test_loss':mse/float(target_scale)**2}
    score=calc(clipped)
    score.update({f'raw_{k}':v for k,v in calc(raw).items() if k!='test_loss'})
    score['test_loss_raw']=calc(raw)['test_loss']
    score['prediction_negative_count']=int((raw<0).sum())
    score['prediction_min_raw']=float(raw.min())
    score['clipping_applied']=True
    return score,clipped

def seed_all(threads=3):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
def train_model(name, model_cls, args=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=EPOCHS)
    parser.add_argument('--patience',type=int,default=PATIENCE)
    parser.add_argument('--resume',action='store_true',help='Kesilen eğitimin son checkpointinden devam et')
    opts=parser.parse_args(args)
    # Küçük tekrarlayan katmanlarda CPU thread overheadini azaltır.
    seed_all(1 if name in ["GRU","Hybrid"] else 3)
    splits,sc,meta=prepare()
    root=ROOT/'results'; root.mkdir(exist_ok=True); (ROOT/'models').mkdir(exist_ok=True)
    (root/'data_summary.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    loaders={}
    train_generator=torch.Generator().manual_seed(SEED)
    for name_split,(x,y,_) in splits.items():
        loaders[name_split]=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),
            batch_size=BATCH,shuffle=name_split=='train',generator=train_generator if name_split=='train' else torch.Generator().manual_seed(SEED))
    model=model_cls(len(meta['features']))
    optimizer=torch.optim.Adam(model.parameters(),lr=LR)
    loss_fn=nn.MSELoss()
    history=[]; best=float('inf'); best_state=None; stale=0; start=time.time()
    checkpoints=ROOT/'.checkpoints'; checkpoints.mkdir(exist_ok=True)
    checkpoint=checkpoints/f'{name}.pt'; first_epoch=1
    if opts.resume and checkpoint.exists():
        state=torch.load(checkpoint,weights_only=True)
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        history=state['history']; best=state['best']; best_state=state['best_state']; best_epoch=state['best_epoch']; stale=state['stale']
        torch.set_rng_state(state['torch_rng']); train_generator.set_state(state['loader_rng'])
        first_epoch=opts.epochs+1 if stale>=opts.patience else len(history)+1
        print(f'{name}: {first_epoch}. epoch ile devam',flush=True)
    for epoch in range(first_epoch,opts.epochs+1):
        model.train(); total=0
        for x,y in loaders['train']:
            optimizer.zero_grad(); loss=loss_fn(model(x),y); loss.backward(); optimizer.step()
            total+=loss.item()*len(y)
        model.eval(); val=0
        with torch.no_grad():
            for x,y in loaders['val']:
                val+=loss_fn(model(x),y).item()*len(y)
        train_loss=total/len(splits['train'][1]); val_loss=val/len(splits['val'][1])
        history.append({'epoch':epoch,'train_loss':train_loss,'val_loss':val_loss})
        print(f'{name} {epoch:02d}: train={train_loss:.5f} val={val_loss:.5f}',flush=True)
        if val_loss < best:
            best=val_loss; best_state=copy.deepcopy(model.state_dict()); best_epoch=epoch; stale=0
        else: stale+=1
        # Atomik kayıt: kesinti halinde tamamlanmış son epoch tekrar kullanılabilir.
        temp=checkpoint.with_suffix('.tmp')
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'history':history,'best':best,'best_state':best_state,'best_epoch':best_epoch,'stale':stale,'torch_rng':torch.get_rng_state(),'loader_rng':train_generator.get_state()},temp)
        temp.replace(checkpoint)
        if stale>=opts.patience: break
    model.load_state_dict(best_state); model.eval()
    predictions=[]; attention=[]
    with torch.no_grad():
        for x,_ in loaders['test']:
            predictions.append(model(x).numpy())
            if hasattr(model,'attention_weights'):
                attention.append(model.attention_weights.numpy())
    predicted=np.concatenate(predictions)
    ytest=splits['test'][1]
    actual=sc.inverse_transform(ytest.reshape(-1,1)).ravel()
    pred=sc.inverse_transform(predicted.reshape(-1,1)).ravel()
    # Float32 dönüşümünden bağımsız olarak gerçek hedefleri ham tablodan al.
    actual=load_raw().loc[splits['test'][2],'pm2.5'].to_numpy()
    pred_raw=pred.copy()
    score,pred=score_predictions(actual,pred_raw,float(sc.scale_[0]))
    m={'model':name,**score,'best_val_loss':best,
       'best_epoch':best_epoch,'epochs_run':len(history),'early_stopped':stale>=opts.patience,
       'parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
       'seconds':round(time.time()-start,2)}
    pd.DataFrame(history).to_csv(root/f'{name}_history.csv',index=False)
    pd.DataFrame({'timestamp':splits['test'][2],'actual':actual,'predicted':pred,'predicted_raw':pred_raw}).to_csv(root/f'{name}_predictions.csv',index=False)
    (root/f'{name}_metrics.json').write_text(json.dumps(m,indent=2),encoding='utf-8')
    if attention: np.save(root/f'{name}_attention.npy',np.concatenate(attention))
    torch.save(best_state,ROOT/'models'/f'{name}.pt')
    checkpoint.unlink(missing_ok=True)
    print(m,flush=True)
    return m
