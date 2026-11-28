"""Train shared attention over possible clock anchors directly from purchase labels."""
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from torch import nn

from research.exp_receipt_dictionary import CACHE, ROOT, WORK
from research.rerank import compare


def events(cohort, width=18):
    items = pd.read_parquet(ROOT/'orders.parquet').join(cohort.scoring_date,on='customer_id')
    items['age'] = (items.scoring_date-pd.to_datetime(items.order_date)).dt.days
    items = items[items.age>=14].merge(pd.read_parquet(ROOT/'products.parquet'),on='product_id')
    keys = ['customer_id','age','order_id']
    groups = items.groupby(keys)
    b = groups.agg(price=('paid_price','mean'),loyalty=('loyalty_percent','mean'),
                   discount=('discount_percent','mean'),lines=('product_id','size')).reset_index()
    for col in ['category','category2','gender_product']:
        count = items.groupby(keys+[col]).size().rename('n').reset_index()
        dominant = count.sort_values(['n',col],ascending=[False,True]).drop_duplicates(keys)
        b = b.merge(dominant[keys+[col]],on=keys)
    b = b.sort_values(keys,ascending=[True,True,False])
    g = b.groupby('customer_id')
    rank = g.cumcount()
    age = b.age
    gap = g.age.shift(-1)-age
    typical = gap.groupby(b.customer_id).transform('median')
    fields = [np.log1p(age)/5, np.log1p(gap)/4, np.log1p(typical)/4, np.log1p(rank),
              np.log1p(g.age.transform('size'))/3, np.log1p(b.price)/4,b.loyalty/20,
              b.discount/50,np.log1p(b.lines), (age-g.age.transform('min'))/180]
    for col in ['category','category2','gender_product']:
        group = b.groupby(['customer_id',col])
        fields.extend([group.cumcount()/5, group.age.transform('size')/g.age.transform('size')])
        for j in range(4):
            marker = b[col].where(rank==j).groupby(b.customer_id).transform('first')
            fields.append(b[col].eq(marker))
        if col=='category':
            fields.extend(pd.get_dummies(b[col]).to_numpy().T)
    for period in [typical, gap, g.age.transform('mean')-g.age.transform('min')]:
        due = period-age
        fields.extend([np.arcsinh((due-45)/30),np.exp(-.5*((due-45)/25)**2),due.between(0,90)])
    values = np.column_stack(fields).astype('float32')
    valid = rank < width
    i = cohort.index.get_indexer(b.customer_id[valid])
    j = rank[valid].to_numpy()
    tensor = np.zeros((len(cohort),width,len(fields)),dtype='float32')
    tensor[i,j] = np.nan_to_num(values[valid]).clip(-6,6)
    mask = np.zeros(tensor.shape[:2],bool)
    mask[i,j] = True
    return torch.from_numpy(tensor), torch.from_numpy(mask)


class AnchorModel(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(size,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.importance = nn.Linear(32,4)
        self.predict = nn.Sequential(nn.Linear(160,48),nn.SiLU(), nn.Dropout(.15),nn.Linear(48,1))

    def forward(self,x,mask):
        h = self.encoder(x)
        weights = self.importance(h).masked_fill(~mask[:,:,None],-1e6).softmax(dim=1)
        pooled = weights.transpose(1,2).bmm(h).flatten(1)
        return self.predict(torch.cat([h[:,0],pooled],dim=1)).flatten()


def run():
    torch.set_num_threads(3)
    clients = pd.read_parquet(CACHE/'cohorts.parquet')
    x, mask = events(clients)
    y = torch.tensor(clients.target.fillna(0).to_numpy(dtype='float32'))
    jan = [pd.read_parquet(ROOT/f'research/oof/january_fold_{i}.parquet').quarters for i in range(5)]
    priors = [pd.read_parquet(ROOT/f'research/oof/tail_predictions_{m}.parquet').lightgbm_plain_half for m in [2,3,4]]
    prior = pd.concat(jan+priors).reindex(clients.index)
    logits = torch.tensor(logit(prior.clip(.0001,.9999)).to_numpy(dtype='float32'))
    months = clients.scoring_date.dt.month.to_numpy()
    rows = []
    for m in [2,3,4]:
        fit = torch.tensor(np.flatnonzero(months<m))
        test = torch.tensor(np.flatnonzero(months==m))
        ids = clients.index[test.numpy()]
        n = pd.read_parquet(CACHE/f'features_{m}.parquet',columns=['n_orders']).n_orders
        for variant in ['offset','independent']:
            if m==4 and variant!=best['variant']:
                continue
            torch.manual_seed(127)
            model = AnchorModel(x.shape[-1])
            opt = torch.optim.AdamW(model.parameters(),lr=.001)
            forecasts = []
            for epoch in range(14):
                model.train()
                for idx in fit[torch.randperm(len(fit))].split(384):
                    raw = model(x[idx],mask[idx])
                    score = raw+logits[idx] if variant=='offset' else raw
                    loss = nn.functional.binary_cross_entropy_with_logits(score,y[idx])
                    if variant=='offset':
                        loss = loss+.025*raw.square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                if epoch in (5,9,13):
                    model.eval()
                    with torch.no_grad():
                        forecasts.append(torch.cat([model(x[idx],mask[idx]) for idx in test.split(512)]).numpy())
            raw = np.mean(forecasts,axis=0)
            change = raw if variant=='offset' else raw-logits[test].numpy()
            for w in [.25,.5]:
                score = pd.Series(expit(logits[test].numpy()+w*change),index=ids,name='score')
                if m<4:
                    rows.append(dict(month=m,variant=variant,weight=w,**compare(clients.target.loc[ids].astype(int),score,prior.loc[ids],n)))
                elif w==best['weight']:
                    score.to_frame().to_parquet(WORK/'order_attention_april.parquet')
            if m<4:
                pd.DataFrame(rows).to_csv(ROOT/'research/results/order_attention.csv',index=False)
        if m==2:
            best=max(rows,key=lambda r:r['ap20'])
            print('February',best,flush=True)
        if m==3:
            check=next(r for r in rows if r['month']==3 and r['variant']==best['variant'] and r['weight']==best['weight'])
            print('March',check,flush=True)
            if best['ap20']<=.7785233428848994 or check['ap20']<=.785118034003418:
                break


if __name__=='__main__':
    WORK.mkdir(parents=True,exist_ok=True)
    run()
