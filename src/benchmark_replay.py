"""Reconstruct the main benchmark tables from anonymized group error facts.

Absolute errors pool held-out cells within the original trial. Centered errors
and defined correlations first average cells within trial. Neither raw targets
nor predictions, estimator packages, or precomputed article tables are read.
"""
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

METHODS = ['training_mean','mlp','extra_trees','random_forest','hgb_AG','tabm','realmlp','xrfm','primary']
LABELS = dict(zip(METHODS,['Historical mean','MLP','Extra Trees','Random forest','HGB','TabM','RealMLP-TD','xRFM','Trial-centered ridge']))

def mean(values):
    values=[v for v in values if v is not None and math.isfinite(v)]
    return fmean(values) if values else None

def difference(a,b):
    return a-b if a is not None and b is not None else None

def write_csv(path, columns, rows):
    with Path(path).open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:'NA' if row.get(k) is None else row[k] for k in columns})

def read_cells(path):
    with gzip.open(path,'rt',newline='') as stream:
        cells=list(csv.DictReader(stream))
    for c in cells:
        for key in ['trial','year','entries','genotypes']: c[key]=int(c[key])
        for key in ['abs_error_sum','squared_error_sum','error_sum','centered_mae','rho']:
            c[key]=None if c[key]=='NA' else float(c[key])
        if c['entries']<1 or c['squared_error_sum']<0: raise ValueError('invalid group statistics')
    keys=[tuple(c[k] for k in ['experiment','scope','method','fit_split','trial']) for c in cells]
    if len(set(keys))!=len(keys): raise ValueError('duplicate group facts')
    return cells

def trials(cells):
    groups=defaultdict(list)
    for c in cells: groups[c['trial']].append(c)
    result=[]
    for tid,group in sorted(groups.items()):
        n=sum(c['entries'] for c in group)
        result.append(dict(trial=tid,entries=n,year=group[0]['year'],
            mae=sum(c['abs_error_sum'] for c in group)/n,
            rmse=math.sqrt(sum(c['squared_error_sum'] for c in group)/n),
            bias=sum(c['error_sum'] for c in group)/n,
            centered_mae=mean(c['centered_mae'] for c in group),
            rho=mean(c['rho'] for c in group)))
    return result

def aggregate(cells,sst=None):
    t=trials(cells)
    if not t: raise ValueError('empty required comparison')
    d={k:mean(r[k] for r in t) for k in ['mae','rmse','bias','centered_mae','rho']}
    d.update(entries=sum(c['entries'] for c in cells),trials=len(t),cells=len(cells),
        ranked_cells=sum(c['rho'] is not None for c in cells),ranked_trials=sum(r['rho'] is not None for r in t))
    d['r2']=1-sum(c['squared_error_sum'] for c in cells)/sst if sst else None
    return d

def paired_rho(left,right):
    keys=lambda c:(c['trial'],c['fit_split'])
    a={keys(c):c for c in left};b={keys(c):c for c in right}
    if a.keys()!=b.keys(): raise ValueError('unmatched comparison support')
    per_trial=defaultdict(list)
    for key in a:
        delta=difference(a[key]['rho'],b[key]['rho'])
        if delta is not None:per_trial[key[0]].append(delta)
    return mean(mean(v) for v in per_trial.values())

def build(input_dir,output_dir):
    input_dir=Path(input_dir);output_dir=Path(output_dir)
    cells=read_cells(input_dir/'benchmark_cells.csv.gz')
    den={(r['experiment'],r['scope']):r for r in json.loads((input_dir/'benchmark_denominators.json').read_text())}
    def select(e,m,scope='all',fold=None,year=None):
        base_scope='all' if scope=='at_least_3_genotypes' else scope
        return [c for c in cells if c['experiment']==e and c['method']==m and c['scope']==base_scope
                and (scope!='at_least_3_genotypes' or c['genotypes']>=3)
                and (fold is None or c['fit_split']==fold) and (year is None or c['year']==year)]
    def score(e,m,scope='all',fold=None,year=None):
        chosen=select(e,m,scope,fold,year)
        sst=den[(e,scope)]['sst'] if fold is None and year is None else None
        if fold is None and year is None and sum(c['entries'] for c in chosen)!=den[(e,scope)]['entries']:
            raise ValueError('missing prediction groups')
        return aggregate(chosen,sst)
    full={(e,m):score(e,m) for e in ['G3','G2'] for m in METHODS}
    large={(e,m):score(e,m,'at_least_3_genotypes') for e in ['G3','G2'] for m in METHODS}
    omitted={m:score('G3',m,'omit_GID_9411') for m in METHODS}
    tables={8:[],9:[],11:[],12:[],13:[]}
    for m in METHODS:
        a,b=full['G3',m],full['G2',m]
        tables[8].append(dict(method=LABELS[m],later_rho=a['rho'],later_cmae=a['centered_mae'],later_rmse=a['rmse'],historical_rho=b['rho'],historical_cmae=b['centered_mae'],historical_rmse=b['rmse']))
        gains=[] if m in ['primary','training_mean'] else [paired_rho(select('G3','primary',year=y),select('G3',m,year=y)) for y in [2017,2018,2019,2020]]
        fs=[score('G2',m,fold='G2_F'+str(i)) for i in range(1,6)]
        rhos=[s['rho'] for s in fs if s['rho'] is not None]
        tables[9].append(dict(method=LABELS[m],year_delta_rho_min=min(gains) if gains else None,year_delta_rho_max=max(gains) if gains else None,fold_rho_min=min(rhos) if rhos else None,fold_rho_max=max(rhos) if rhos else None,fold_cmae_min=min(s['centered_mae'] for s in fs),fold_cmae_max=max(s['centered_mae'] for s in fs)))
        x,y=large['G3',m],large['G2',m]
        pairs=[c for c in select('G3',m) if c['entries']==2 and c['genotypes']==2]
        if len(pairs)!=18:raise ValueError('Incomplete two-line comparison support')
        defined_pairs=[c for c in pairs if c['rho'] is not None]
        correct=sum(c['rho']>0 for c in defined_pairs) if defined_pairs else None
        tables[11].append(dict(method=LABELS[m],correct_of_18=correct,later_rho=x['rho'],later_cmae=x['centered_mae'],historical_rho=y['rho'],historical_cmae=y['centered_mae']))
        o=omitted[m]
        tables[12].append(dict(method=LABELS[m],reduced_rho=o['rho'],change_rho=difference(o['rho'],a['rho']),reduced_cmae=o['centered_mae'],change_cmae=o['centered_mae']-a['centered_mae']))
        tables[13].append(dict(method=LABELS[m],later_bias=a['bias'],later_r2=a['r2'],historical_bias=b['bias'],historical_r2=b['r2']))
    # Raw-control rows are independently generated by residual_replay.
    for number,rows in tables.items():
        if number not in [11,12]:write_csv(output_dir/f'table_{number:02}.csv',list(rows[0]),rows)
    order=['primary','mlp','extra_trees','random_forest','hgb_AG','tabm','realmlp','xrfm']
    figures={key:[group[e,m]['rho'] for m in order] for key,e,group in [('later','G3',full),('hist','G2',full),('later3','G3',large),('hist3','G2',large)]}
    ranks=[]
    for e in ['G3','G2']:
        for m in METHODS:
            d=full[e,m]
            ranks.append(dict(evaluation=e,method=LABELS[m],mae=d['mae'],mae_rank=1+sum(full[e,k]['mae']<d['mae'] for k in METHODS),centered_mae_rank=1+sum(full[e,k]['centered_mae']<d['centered_mae'] for k in METHODS),rho_rank=None if d['rho'] is None else 1+sum(full[e,k]['rho'] is not None and full[e,k]['rho']>d['rho'] for k in METHODS)))
    write_csv(output_dir/'benchmark_endpoint_ranks.csv',list(ranks[0]),ranks)
    if [r['mae_rank'] for r in ranks if r['method']==LABELS['primary']] != [5,8]:
        raise ValueError('original primary endpoint ordering changed')
    return dict(figures=figures,table_11=tables[11],table_12=tables[12],group_records=len(cells),forecast_cells=54,row_predictions=56790)
