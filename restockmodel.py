import numpy as np, pandas as pd, json, lightgbm as lgb

rng = np.random.default_rng(7)
DAYS = 84
START = pd.Timestamp('2026-09-20')  # 12 weeks ending Sat 12 Dec
dates = pd.date_range(START, periods=DAYS, freq='D')

# festivals inside / just after the window
FEST = set(pd.to_datetime(['2026-10-20','2026-10-21','2026-11-08','2026-11-09','2026-12-25']))

ITEMS = [
 # name, category, unit, base, shelf_days, perishable, weekend_lift, festival_lift
 ('Milk 500ml','Dairy','pkt',26,2,1,1.30,1.05),
 ('Curd 200g','Dairy','pkt',11,5,1,1.20,1.10),
 ('Paneer 200g','Dairy','pkt',4.0,4,1,1.35,1.30),
 ('Butter 100g','Dairy','pkt',2.2,30,0,1.15,1.40),
 ('Bread 400g','Bakery','loaf',13,3,1,1.22,1.05),
 ('Bun pack','Bakery','pkt',7,2,1,1.30,1.00),
 ('Eggs 6s','Dairy','pkt',9,7,1,1.25,1.10),
 ('Banana 1kg','Produce','kg',7,3,1,1.20,1.00),
 ('Tomato 1kg','Produce','kg',6,5,1,1.15,1.00),
 ('Onion 1kg','Produce','kg',8,14,0,1.10,1.00),
 ('Atta 5kg','Staples','bag',3.1,180,0,1.05,1.35),
 ('Rice 5kg','Staples','bag',2.6,180,0,1.05,1.30),
 ('Toor dal 1kg','Staples','pkt',3.4,180,0,1.05,1.25),
 ('Sugar 1kg','Staples','pkt',4.2,365,0,1.05,1.20),
 ('Sunflower oil 1L','Staples','btl',3.0,365,0,1.10,1.30),
 ('Tea powder 250g','Beverages','pkt',3.6,365,0,1.10,1.20),
 ('Coffee 50g','Beverages','pkt',1.4,365,0,1.10,1.15),
 ('Cold drink 750ml','Beverages','btl',8,120,0,1.45,1.15),
 ('Water 1L','Beverages','btl',11,180,0,1.35,1.05),
 ('Juice 200ml','Beverages','pkt',5,90,0,1.30,1.10),
 ('Biscuits','Snacks','pkt',14,120,0,1.18,1.15),
 ('Chips','Snacks','pkt',9,90,0,1.30,1.10),
 ('Namkeen 200g','Snacks','pkt',5,60,0,1.25,1.20),
 ('Chocolate','Snacks','bar',7,180,0,1.20,1.30),
 ('Soap','Household','bar',4.5,730,0,1.08,1.10),
 ('Detergent 1kg','Household','pkt',2.4,730,0,1.05,1.15),
 ('Toothpaste 100g','Household','tube',1.9,730,0,1.05,1.10),
 ('Shampoo sachet','Household','pkt',12,365,0,1.10,1.05),
]
DOW_LIFT = np.array([1.02,0.92,0.94,0.96,1.02,1.14,1.26])  # Mon..Sun

rows=[]
for i,(name,cat,unit,base,shelf,per,wk,fl) in enumerate(ITEMS):
    for d in dates:
        dom=d.day
        pay = 1.22 if dom<=5 else (1.14 if dom>=26 else 1.0)
        lift = 1.0 + (DOW_LIFT[d.dayofweek]-1.0)*(wk-1.0)/(wk-1.0 if wk>1 else 1)
        lift = DOW_LIFT[d.dayofweek] if wk>1 else 1.0
        lift = 1.0 + (DOW_LIFT[d.dayofweek]-1.0)*wk
        fest = fl if d in FEST else 1.0
        noise = rng.normal(1.0, 0.16)
        q = base*lift*pay*fest*noise
        rows.append((name,cat,unit,shelf,per,d.date(),int(d.dayofweek),dom,int(d in FEST),
                     max(0,int(round(q)))))
df = pd.DataFrame(rows, columns=['item','category','unit','shelf_days','perishable',
                                 'date','dow','dom','festival','sold'])
df.to_csv('seed_sales.csv', index=False)
print('seed rows', len(df), 'items', df.item.nunique(), 'days', DAYS)

# ---------- features
def add_feats(g):
    g = g.sort_values('date').copy()
    g['lag7'] = g['sold'].shift(7)
    g['lag1'] = g['sold'].shift(1)
    g['roll7'] = g['sold'].shift(1).rolling(7).mean()
    g['roll28'] = g['sold'].shift(1).rolling(28).mean()
    g['pay'] = ((g['dom']<=5)|(g['dom']>=26)).astype(int)
    return g
df = df.groupby('item', group_keys=False).apply(add_feats)
df['trend'] = (df['roll7']/df['roll28']).fillna(1.0)
codes = {n:i for i,n in enumerate(sorted(df['item'].unique()))}
df['icode'] = df['item'].map(codes).astype('category')
F = ['icode','dow','pay','festival','lag7','lag1','roll7','roll28','trend']
d = df.dropna(subset=F).reset_index(drop=True)

cut = d['date'].max() - pd.Timedelta(days=6)
tr, va = d[d['date']<cut], d[d['date']>=cut]
params = dict(objective='regression', metric='mae', learning_rate=0.06, num_leaves=31,
              min_data_in_leaf=20, feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
              verbose=-1, num_threads=1, seed=7)
m = lgb.train(params, lgb.Dataset(tr[F], tr['sold'], categorical_feature=['icode']), num_boost_round=400)
va = va.copy(); va['pred'] = np.maximum(m.predict(va[F]), 0)
naive = va['lag7'].fillna(va['roll7'])
def wape(a,p): return float(np.abs(a-p).sum()/max(a.sum(),1)*100)
def mae(a,p): return float(np.abs(a-p).mean())
met = {'holdout_days':7,'model_mae':round(mae(va['sold'],va['pred']),3),
       'naive_mae':round(mae(va['sold'],naive),3),
       'model_wape':round(wape(va['sold'],va['pred']),2),
       'naive_wape':round(wape(va['sold'],naive),2)}
print(met)
json.dump(met, open('metrics.json','w'), indent=1)

# ---------- refit on everything, forecast next 7 days
m2 = lgb.train(params, lgb.Dataset(d[F], d['sold'], categorical_feature=['icode']), num_boost_round=400)
last = pd.Timestamp(df['date'].max())
fut=[]
for (name,cat,unit,base,shelf,per,wk,fl) in ITEMS:
    h = df[df['item']==name].sort_values('date')
    sold = h['sold'].tolist()
    for k in range(1,8):
        dt = last + pd.Timedelta(days=k)
        fut.append({'item':name,'date':str(dt.date()),
                    'icode':codes[name],'dow':dt.dayofweek,
                    'pay':int(dt.day<=5 or dt.day>=26),'festival':int(dt in FEST),
                    'lag7':float(sold[-7+k-1]),'lag1':float(sold[-1]),
                    'roll7':float(np.mean(sold[-7:])),
                    'roll28':float(np.mean(sold[-28:])),
                    'trend':float(np.mean(sold[-7:])/max(np.mean(sold[-28:]),1e-9))})
FX = pd.DataFrame(fut)
FX['icode'] = pd.Categorical(FX['icode'], categories=sorted(codes))
FX['pred'] = np.maximum(m2.predict(FX[F]), 0)
fc = FX[['item','date','pred']].copy()

out=[]
PRICE = {'Milk 500ml':30,'Curd 200g':25,'Paneer 200g':90,'Butter 100g':60,'Bread 400g':45,
 'Bun pack':25,'Eggs 6s':60,'Banana 1kg':50,'Tomato 1kg':40,'Onion 1kg':35,'Atta 5kg':250,
 'Rice 5kg':300,'Toor dal 1kg':180,'Sugar 1kg':50,'Sunflower oil 1L':150,'Tea powder 250g':130,
 'Coffee 50g':200,'Cold drink 750ml':40,'Water 1L':20,'Juice 200ml':20,'Biscuits':30,'Chips':20,
 'Namkeen 200g':50,'Chocolate':20,'Soap':45,'Detergent 1kg':120,'Toothpaste 100g':95,'Shampoo sachet':2}
COVER = {'Milk 500ml':0.8,'Curd 200g':6.5,'Paneer 200g':1.0,'Butter 100g':12,'Bread 400g':0.7,
 'Bun pack':2.0,'Eggs 6s':3.0,'Banana 1kg':4.5,'Tomato 1kg':1.0,'Onion 1kg':8,'Atta 5kg':10,
 'Rice 5kg':9,'Toor dal 1kg':8,'Sugar 1kg':11,'Sunflower oil 1L':9,'Tea powder 250g':10,
 'Coffee 50g':14,'Cold drink 750ml':7,'Water 1L':6,'Juice 200ml':2.0,'Biscuits':8,'Chips':5,
 'Namkeen 200g':6,'Chocolate':9,'Soap':12,'Detergent 1kg':14,'Toothpaste 100g':11,'Shampoo sachet':4}
meta = {x[0]:{'category':x[1],'unit':x[2],'shelf_days':int(x[4]),'perishable':int(x[5]),
              'price':PRICE[x[0]]} for x in ITEMS}
hist = df.groupby('item')['sold'].apply(list).to_dict()
dnames=['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
out=[]
for name, mm in meta.items():
    f7 = fc[fc['item']==name].sort_values('date')
    daily = [round(float(v),1) for v in f7['pred']]
    week = float(sum(daily))
    h = hist[name]
    daily_mean = float(np.mean(h[-7:]))
    cover = COVER[name]
    stock = int(round(daily_mean*cover))
    per = bool(mm['perishable']); shelf = mm['shelf_days']
    days_coverable = int(min(7, shelf)) if per else 7
    need = sum(daily[:days_coverable]) if per else week
    order = max(0, int(round(need - stock)))
    # what will expire before it sells
    will_sell = min(stock, sum(daily[:shelf]) if per else stock)
    wasted = int(max(0, round(stock - will_sell))) if per else 0
    waste_val = int(round(wasted*mm['price']))
    if per and wasted > 0: risk='wastage'
    elif stock < 1.5*daily_mean: risk='stockout'
    else: risk='ok'
    peak = int(np.argmax(daily))
    if risk=='wastage':
        reason = f"{wasted} will expire before they sell, Rs {waste_val} lost"
    elif risk=='stockout':
        reason = f"sells about {daily_mean:.0f} a day, only {stock} left, {daily[peak]:.0f} on {dnames[peak]}"
    else:
        reason = f"sells about {daily_mean:.0f} a day, {daily[peak]:.0f} on {dnames[peak]}, stock is healthy"
    out.append({'item':name, **mm, 'history':h[-28:], 'daily_forecast':daily,
                'week_forecast':round(week,1), 'stock_on_hand':stock, 'order_qty':order,
                'wasted_units':wasted, 'waste_value':waste_val, 'reason':reason,
                'risk':risk, 'cover_days':days_coverable})

waste_items = [o for o in out if o['risk']=='wastage']
summary = {'waste_units': sum(o['wasted_units'] for o in waste_items),
           'waste_value': sum(o['waste_value'] for o in waste_items),
           'stockout_items': sum(1 for o in out if o['risk']=='stockout'),
           'order_units': sum(o['order_qty'] for o in out)}
json.dump({'generated_for':str(last.date()),'horizon_days':7,
           'shop':'Sri Lakshmi Stores, Thaiyur','summary':summary,'items':out},
          open('forecast.json','w'), indent=1)
print('summary', summary)
for o in out[:6]:
    print(f"  {o['item']:18s} stock {o['stock_on_hand']:3d} order {o['order_qty']:3d} {o['risk']:9s} | {o['reason']}")
print('wastage:', [(o['item'],o['waste_value']) for o in waste_items])
print('stockout:', [o['item'] for o in out if o['risk']=='stockout'])
print('items out', len(out), 'total order units', sum(o['order_qty'] for o in out))
print('wastage items', [o['item'] for o in out if o['risk']=='wastage'][:6])
