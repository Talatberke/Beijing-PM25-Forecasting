"""Veri keşfi, model mimarileri ve gerçek test çıktılarının görselleştirilmesi."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
from common import ROOT,load_raw,prepare

F=ROOT/'figures'; F.mkdir(exist_ok=True)
R=ROOT/'results'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
colors=['#2c7fb8','#e07a35','#41ab5d','#9a62ba']
def save(fig,name):
    fig.tight_layout(); fig.savefig(F/f'{name}.png',dpi=150,bbox_inches='tight'); plt.close(fig)
def eda():
    raw=load_raw(); pm=raw['pm2.5']; splits,_,meta=prepare()
    fig,ax=plt.subplots(2,1,figsize=(10,6))
    ax[0].plot(pm.resample('D').mean(),color=colors[0],lw=.65); ax[0].set(title='Günlük ortalama PM2.5 (2010–2014)',ylabel='µg/m³')
    ax[1].hist(pm.dropna(),bins=65,color=colors[0]); ax[1].set(xlabel='PM2.5 (µg/m³)',ylabel='Saat sayısı',title='Saatlik PM2.5 dağılımı')
    save(fig,'01_pm25_series_distribution')
    yearly=pd.DataFrame({'Gözlenen':pm.notna().groupby(raw.index.year).sum(),'Eksik':pm.isna().groupby(raw.index.year).sum()})
    fig,ax=plt.subplots(1,2,figsize=(10,3.5)); yearly.plot.bar(stacked=True,color=[colors[0],'#d1d5db'],ax=ax[0],rot=0); ax[0].set(title='Yıllara göre veri kapsamı',ylabel='Saat')
    pm.groupby(raw.index.hour).mean().plot(ax=ax[1],marker='o',color=colors[1]); ax[1].set(title='Günün saatlerine göre ortalama',xlabel='Saat',ylabel='µg/m³',xticks=range(0,24,3))
    save(fig,'02_missing_hourly')
    numeric=['pm2.5','DEWP','TEMP','PRES','Iws','Is','Ir']; corr=raw[numeric].corr()
    fig,ax=plt.subplots(figsize=(6.4,5)); im=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
    ax.set_xticks(range(len(numeric)),numeric,rotation=35,ha='right'); ax.set_yticks(range(len(numeric)),numeric)
    for i in range(len(numeric)):
        for j in range(len(numeric)): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',color='white' if abs(corr.iloc[i,j])>.6 else 'black')
    fig.colorbar(im,ax=ax,shrink=.8); ax.set_title('Pearson korelasyonları (betimleyici)')
    save(fig,'03_correlation')
    fig,ax=plt.subplots(2,1,figsize=(10,4.4),gridspec_kw={'height_ratios':[1,1.15]})
    for i,(k,label,start,end) in enumerate([('train','Eğitim','2010-01-01','2013-01-01'),('val','Doğrulama','2013-01-01','2014-01-01'),('test','Test','2014-01-01','2015-01-01')]):
        a,b=pd.Timestamp(start),pd.Timestamp(end); ax[0].barh(0,(b-a).days,left=mdates.date2num(a),height=.7,color=colors[i]); ax[0].text(mdates.date2num(a)+(b-a).days/2,0,f'{label}\n{meta["samples"][k]:,}',ha='center',va='center',color='white',fontweight='bold')
    ax[0].xaxis_date(); ax[0].xaxis.set_major_formatter(mdates.DateFormatter('%Y')); ax[0].set_yticks([]); ax[0].set_title('Hedef zamanına göre kronolojik bölme')
    for i in range(25): ax[1].bar(i,1,width=.92,color=colors[0] if i<24 else colors[1])
    ax[1].set(xticks=[0,5,11,17,23,24],xticklabels=['t−24','t−19','t−13','t−7','t−1','t'],yticks=[],ylim=(0,1.35),title='24 saatlik giriş penceresi ve bir saat sonraki hedef')
    ax[1].text(11,.5,'15 özellik × 24 saat',color='white',ha='center',weight='bold'); ax[1].text(24,1.12,'PM2.5',ha='center',color=colors[1])
    save(fig,'04_split_windows')
def architecture():
    fig,ax=plt.subplots(figsize=(11,5)); ax.set_xlim(0,11); ax.set_ylim(0,5); ax.axis('off')
    rows=[('CNN',['24 × 15','Conv1D 64','Conv1D 64','Flatten + FC64','Dropout + FC1']),
          ('LSTM',['24 × 15','LSTM 64','Son durum','Dropout','FC1']),
          ('GRU',['24 × 15','GRU 64','Son durum','Dropout','FC1']),
          ('Hibrit',['24 × 15','Conv1D 64','GRU 64','Attention','Dropout + FC1'])]
    for i,(name,steps) in enumerate(rows):
        y=4.1-i*1.1; ax.text(.03,y+.25,name,weight='bold',va='center',color=colors[i])
        for j,s in enumerate(steps):
            x=1.15+j*1.94
            special=s=='Attention'; c='#f9dc84' if special else '#eaf1f6'
            ax.add_patch(FancyBboxPatch((x,y),1.70,.5,boxstyle='round,pad=0.07',facecolor=c,edgecolor='#475569'))
            ax.text(x+.85,y+.25,s,ha='center',va='center',fontsize=9,weight='bold' if special else 'normal')
            if j<4: ax.annotate('',xy=(x+1.91,y+.25),xytext=(x+1.72,y+.25),arrowprops=dict(arrowstyle='->',color='#475569'))
    ax.set_title('Dört ağın mimarisi (çıktı: bir PM2.5 tahmini)',fontsize=13)
    save(fig,'05_architectures')
def evaluation():
    names=['CNN','LSTM','GRU','Hybrid']; labels=['CNN','LSTM','GRU','Hibrit']
    metrics=pd.DataFrame([json.loads((R/f'{n}_metrics.json').read_text()) for n in names]); baseline=json.loads((R/'Persistence_metrics.json').read_text())
    pd.concat([pd.DataFrame([baseline]),metrics],ignore_index=True).to_csv(R/'comparison.csv',index=False)
    fig,axs=plt.subplots(2,2,figsize=(10,6.6))
    for n,label,ax in zip(names,labels,axs.flat):
        h=pd.read_csv(R/f'{n}_history.csv'); m=metrics[metrics.model==n].iloc[0]
        ax.plot(h.epoch,h.train_loss,label='Eğitim'); ax.plot(h.epoch,h.val_loss,label='Doğrulama')
        ax.axvline(m.best_epoch,color='#888',ls='--',lw=1,label='En iyi epoch'); ax.set(title=label,xlabel='Epoch',ylabel='MSE (ölçekli)'); ax.legend(fontsize=8)
    save(fig,'06_loss_curves')
    fig,axs=plt.subplots(2,3,figsize=(11,6))
    for k,ax in zip(['R2','MAE','RMSE','MAPE','test_loss','parameters'],axs.flat):
        vals=metrics[k]; bars=ax.bar(labels,vals,color=colors)
        ax.set_title({'R2':'R²','MAPE':'MAPE (%)','test_loss':'Test MSE (ölçekli)','parameters':'Eğitilebilir parametre'}.get(k,k+' (µg/m³)'))
        ax.tick_params(axis='x',labelsize=9); ax.bar_label(bars,labels=[f'{v:.3f}' if k in ['R2','test_loss'] else f'{v:.1f}' if k!='parameters' else f'{v:.0f}' for v in vals],padding=3,fontsize=7)
        ax.set_ylim(0,max(vals)*1.21)
    save(fig,'07_metric_comparison')
    fig,ax=plt.subplots(figsize=(9,4))
    labels_all=['Persistence']+labels
    rmse=[baseline['RMSE']]+metrics['RMSE'].tolist()
    bars=ax.bar(labels_all,rmse,color=['#7c8795']+colors)
    ax.bar_label(bars,fmt='%.2f',padding=3)
    ax.set(title='Son gözlem ile derin ağların karşılaştırılması',
           ylabel='Test RMSE (µg/m³)',ylim=(0,max(rmse)*1.2))
    save(fig,'12_baseline_comparison')
    summary={n:{'negative_count':int(metrics.loc[metrics.model==n,'prediction_negative_count'].iloc[0]),
                'min_raw':float(metrics.loc[metrics.model==n,'prediction_min_raw'].iloc[0])} for n in names}
    (R/'negative_prediction_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    fig,axs=plt.subplots(2,2,figsize=(11,6.4),sharex=True,sharey=True)
    for n,label,ax,c in zip(names,labels,axs.flat,colors):
        p=pd.read_csv(R/f'{n}_predictions.csv',parse_dates=['timestamp']); p=p[(p.timestamp>='2014-01-01')&(p.timestamp<'2014-01-08')]
        ax.plot(p.timestamp,p.actual,label='Gerçek',color='#303030',lw=1.2); ax.plot(p.timestamp,p.predicted,label='Tahmin',color=c,lw=1); ax.set(title=label,ylabel='µg/m³'); ax.legend(fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
    fig.suptitle('Test döneminin ilk haftası: saatlik tahminler')
    save(fig,'08_forecasts')
    fig,axs=plt.subplots(2,2,figsize=(9,7.5),sharex=True,sharey=True)
    for n,label,ax,c in zip(names,labels,axs.flat,colors):
        p=pd.read_csv(R/f'{n}_predictions.csv'); mx=max(p.actual.max(),p.predicted.max()); ax.scatter(p.actual,p.predicted,s=5,alpha=.18,color=c); ax.plot([0,mx],[0,mx],color='#444',ls='--',lw=1); ax.set(title=label,xlabel='Gerçek (µg/m³)',ylabel='Tahmin (µg/m³)')
    save(fig,'09_scatter')
    fig,ax=plt.subplots(figsize=(9,3.5)); a=np.load(R/'Hybrid_attention.npy')
    ax.bar(np.arange(-24,0),a.mean(0),color=colors[3]); ax.axhline(1/24,ls='--',color='#444',label='Eşit ağırlık'); ax.set(title='Hibrit modelin test pencerelerindeki ortalama attention ağırlıkları',xlabel='Hedefe göre saat',ylabel='Ortalama ağırlık',xticks=range(-24,0,2)); ax.legend()
    save(fig,'10_attention')
    fig,ax=plt.subplots(figsize=(9,3.5)); residuals=[]
    for n in names:
        p=pd.read_csv(R/f'{n}_predictions.csv'); residuals.append(p.predicted-p.actual)
    ax.boxplot(residuals,tick_labels=labels,showfliers=False); ax.axhline(0,color='#888',ls='--');ax.set(title='Test kalıntıları (uç noktalar çizimde gösterilmedi)',ylabel='Tahmin − gerçek (µg/m³)')
    save(fig,'11_residuals')
if __name__=='__main__':
    eda(); architecture()
    if all((R/f'{n}_metrics.json').exists() for n in ['CNN','LSTM','GRU','Hybrid']): evaluation()
