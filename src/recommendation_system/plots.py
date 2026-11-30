"""Read-only report plotting. Run python -m recommendation_system.plots --help."""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS = ('SGD', 'SAM', 'SALR', 'BCD')
SEEDS = [616, 617, 618]

def slug(s):
    return re.sub(r'[^a-zA-Z0-9_.-]+', '_', str(s))

def read_csv(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def number(r, *keys):
    for k in keys:
        try:
            v = float(r[k])
            if np.isfinite(v): return v
        except (KeyError, TypeError, ValueError): pass
    return np.nan

def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path.with_suffix('.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(path)

def val(c, field):
    if field == 'gap': return val(c,'validation_loss')-val(c,'train_loss')
    if field in ('ndcg','recall'):
        return number(c.get('validation') or {}, field+'_at_10') if c.get('validation') else number(c, 'validation_'+field, field+'_at_10')
    return number(c,field)

def runs(root):
    for p in sorted(root.rglob('*.json')):
        if any('smoke' in x.lower() for x in p.parts): continue
        try:
            r=json.loads(p.read_text(encoding='utf-8'))
            if isinstance(r,dict) and r.get('checkpoints') and r.get('selected') and not r.get('failure') and int(r.get('seed',-1)) in SEEDS:
                yield p,r
        except (ValueError, OSError, TypeError): continue

def complete(rr):
    return sorted(int(r['seed']) for r in rr)==SEEDS

def curve(ax, rr, axis, field, label):
    curves=[]
    for r in rr:
        xy=sorted({val(c,axis):val(c,field) for c in r['checkpoints'] if np.isfinite(val(c,axis)) and np.isfinite(val(c,field))}.items())
        if not xy: return
        x,y=map(np.asarray,zip(*xy)); curves.append((x,y))
    lo=max(x[0] for x,y in curves); hi=min(x[-1] for x,y in curves)
    if hi<lo: return
    grid=np.unique(np.concatenate([x[(x>=lo)&(x<=hi)] for x,y in curves]))
    yy=np.array([np.interp(grid,x,y) for x,y in curves]); m=yy.mean(0); sd=yy.std(0,ddof=1)
    line,=ax.plot(grid,m,label=label)
    ax.fill_between(grid,m-sd,m+sd,alpha=.15,color=line.get_color())
    ax.scatter([val(r['selected'],axis) for r in rr],[val(r['selected'],field) for r in rr],marker='x',color=line.get_color(),s=22)

def axes_plot(groups, axis, field, output):
    fig,ax=plt.subplots(figsize=(6.4,4))
    for name,rr in groups.items(): curve(ax,rr,axis,field,name)
    ax.set(xlabel=axis.replace('_',' '),ylabel={'ndcg':'NDCG@10','gap':'Validation minus training loss'}.get(field,field.replace('_',' ')))
    ax.grid(alpha=.2); ax.legend(frameon=False); save(fig,output)

def bars(groups, field, output, selected=True):
    names=[]; means=[]; errors=[]
    for name,rr in groups.items():
        a=np.array([val(r['selected'] if selected else r,field) for r in rr]);
        if not np.isfinite(a).all(): continue
        names.append(name); means.append(a.mean()); errors.append(a.std(ddof=1))
    if not names: return
    fig,ax=plt.subplots(figsize=(6.4,4)); ax.bar(names,means,yerr=errors,capsize=3); ax.set_ylabel(field.replace('_',' ')); save(fig,output)

def final_plots(root,out):
    groups=defaultdict(list)
    for p,r in runs(root):
        method=str(r.get('optimizer',r.get('method',''))).upper()
        if method not in METHODS:
            matches=[m for m in METHODS if any(x.upper()==m for x in p.relative_to(root).parts)]
            if len(matches)!=1: print('Unidentified method:',p); continue
            method=matches[0]
        settings=r.get('settings') or {}
        if not all(np.isclose(number(settings,k),.001) for k in ('lambda_f','lambda_w')):
            print('Skipped run with missing/different regularization:',p); continue
        groups[method].append(r)
    groups={m:groups[m] for m in METHODS if complete(groups[m])}
    if set(groups)!=set(METHODS):
        print('Section 10 skipped: need exactly one successful final run per method and seed. Found:',list(groups)); return
    for axis,field,name in [('gradient_work','train_loss','training_loss_vs_work'),('gradient_work','validation_loss','validation_loss_vs_work'),('gradient_work','ndcg','ndcg_vs_work'),('elapsed_seconds','ndcg','ndcg_vs_elapsed'),('gradient_work','gap','gap_vs_work')]:
        axes_plot(groups,axis,field,out/name)
    for field in ('ndcg','recall','train_loss','validation_loss','gap','penalty','gradient_work','elapsed_seconds','training_seconds','updates'):
        bars(groups,field,out/('selected_'+field))
    for field in ('gradient_work','elapsed_seconds','training_seconds'):
        bars(groups,field,out/('total_'+field),False)
    fig,ax=plt.subplots(figsize=(7,4))
    for r in groups['SALR']:
        ds=[d[2] if isinstance(d,list) and len(d)>2 else d for d in r.get('diagnostics',[])]
        ds=[d for d in ds if isinstance(d,dict) and np.isfinite(number(d,'gradient_work')) and np.isfinite(number(d,'learning_rate'))]
        if not ds: continue
        line,=ax.plot([d['gradient_work'] for d in ds],[d['learning_rate'] for d in ds],label=str(r['seed']),lw=.7)
        for good,marker in [(True,'o'),(False,'x')]:
            pp=[d for d in ds if d.get('probe_performed') and (d.get('probe_status')=='valid')==good]
            ax.scatter([d['gradient_work'] for d in pp],[d['learning_rate'] for d in pp],s=9,marker=marker,color=line.get_color())
    ax.set(xlabel='Triplet-gradient evaluations',ylabel='Applied SALR learning rate'); ax.legend(frameon=False); save(fig,out/'salr_learning_rate')
    for xfield in ('train_loss','gap','elapsed_seconds','gradient_work'):
        fig,ax=plt.subplots(figsize=(6.4,4))
        for m,rr in groups.items(): ax.scatter([val(r['selected'],xfield) for r in rr],[val(r['selected'],'ndcg') for r in rr],label=m)
        ax.set(xlabel=xfield.replace('_',' '),ylabel='Validation NDCG@10'); ax.legend(frameon=False); save(fig,out/('ndcg_vs_'+xfield+'_selected'))
    rows=[]
    for m,rr in groups.items():
        for r in rr:
            row={'method':m,'seed':r['seed']}; row.update({k:val(r['selected'],k) for k in ('train_loss','validation_loss','gap','penalty','ndcg','recall','gradient_work','elapsed_seconds','training_seconds','updates','accepted_block_updates','completed_sweeps')}); row.update({'total_'+k:val(r,k) for k in ('gradient_work','elapsed_seconds','training_seconds')}); rows.append(row)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'selected_checkpoints.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def heatmaps(root,out):
    for p in sorted(root.rglob('all_runs.csv')):
        if 'regularization' not in str(p).lower(): continue
        rr=read_csv(p); groups=defaultdict(dict)
        for r in rr:
            m=str(r.get('optimizer','')).upper(); a,b=number(r,'lambda_f'),number(r,'lambda_w'); z=number(r,'selected_ndcg','selected_validation_ndcg','validation_ndcg','ndcg_at_10')
            if m not in METHODS or number(r,'seed')!=616 or not np.isfinite([a,b,z]).all() or r.get('failure') or str(r.get('success','true')).lower() in ('false','0'): continue
            if (a,b) in groups[m]: raise ValueError(f'Duplicate penalty pair in {p}: {m,a,b}')
            groups[m][a,b]=z
        for m,d in groups.items():
            aa=sorted({a for a,b in d}); bb=sorted({b for a,b in d}); Z=np.array([[d.get((a,b),np.nan) for b in bb] for a in aa]); fig,ax=plt.subplots(figsize=(7,5)); im=ax.imshow(Z,aspect='auto'); fig.colorbar(im,ax=ax,label='Validation NDCG@10')
            ax.set(xticks=range(len(bb)),xticklabels=[f'{b:.1g}' for b in bb],yticks=range(len(aa)),yticklabels=[f'{a:.1g}' for a in aa],xlabel=r'$\lambda_w$',ylabel=r'$\lambda_f$',title=m+' — seed 616')
            for i,j in np.ndindex(Z.shape):
                if np.isfinite(Z[i,j]): ax.text(j,i,f'{Z[i,j]:.3f}',ha='center',va='center',fontsize=7)
            save(fig,out/slug(str(p.parent.relative_to(root)))/(m.lower()+'_regularization_heatmap'))

def archived(root,out):
    groups=defaultdict(list)
    for p,r in runs(root):
        if 'final_training' in p.parts: continue
        # Group only identical optimizer and experiment settings, within a run family.
        opt=r.get('optimizer_settings') or {}; settings=r.get('settings') or {}
        family=str(p.parent.relative_to(root)); family=re.sub(r'(?i)seed[_-]?\d+','seed',family)
        key=(family,json.dumps(opt,sort_keys=True),json.dumps(settings,sort_keys=True))
        groups[key].append(r)
    for (family,opt,settings),rr in groups.items():
        if not complete(rr): continue
        dest=out/slug(family)
        for axis,field,name in [('gradient_work','train_loss','train_loss'),('gradient_work','validation_loss','validation_loss'),('gradient_work','gap','gap'),('gradient_work','ndcg','ndcg'),('elapsed_seconds','ndcg','ndcg_time')]: axes_plot({'three seeds':rr},axis,field,dest/name)

def sensitivities(root,out):
    for p in sorted(root.rglob('configuration_summary.csv')):
        rr=read_csv(p)
        for variable in ('learning_rate','radius','probe_step_size','ascent_steps','descent_steps','probe_interval','step','inner_iterations','max_iterations','cg_tolerance'):
            series=defaultdict(list)
            for r in rr:
                x=number(r,variable); y=number(r,'mean_ndcg','mean_selected_ndcg','selected_ndcg_mean','ndcg_mean','mean_validation_ndcg'); e=number(r,'std_ndcg','std_selected_ndcg','selected_ndcg_sd','ndcg_sd','std_validation_ndcg')
                if not np.isfinite([x,y,e]).all() or x<=0: continue
                if str(r.get('eligible','true')).lower() in ('false','0'): continue
                fixed=tuple((k,r.get(k,'')) for k in ('solver','learning_rate','radius','probe_step_size','ascent_steps','descent_steps','probe_interval','step','inner_iterations','max_iterations','cg_tolerance','lambda_f','lambda_w') if k!=variable)
                series[fixed].append((x,y,e))
            series={k:v for k,v in series.items() if len(v)>1 and len({x for x,y,e in v})==len(v)}
            if not series: continue
            fig,ax=plt.subplots(figsize=(7,4))
            for k,pts in series.items():
                x,y,e=zip(*sorted(pts)); ax.errorbar(x,y,yerr=e,marker='o',capsize=3,label=', '.join(f'{a}={b}' for a,b in k if b))
            ax.set(xlabel=variable.replace('_',' '),ylabel='Validation NDCG@10',xscale='log'); ax.legend(fontsize=6,frameon=False); save(fig,out/slug(str(p.parent.relative_to(root)))/(variable+'_sensitivity'))

def evaluation_plots(p,out):
    if not p.exists(): print('Section 11 skipped: missing',p); return
    rows=read_csv(p)
    for task in ('ordinary','cold'):
        for split in ('validation','test'):
            g=defaultdict(list)
            for r in rows:
                if r.get('task')==task and r.get('split')==split: g[r['method']].append(r)
            for metric in ('recall_at_10','ndcg_at_10'):
                labels=[]; means=[]; errors=[]
                for name,rr in g.items():
                    baseline=name.lower() in ('random','popularity','description_similarity')
                    if (baseline and len(rr)!=1) or (not baseline and sorted(number(r,'seed') for r in rr)!=SEEDS): print('Incomplete or duplicate evaluation:',name,task,split); continue
                    v=np.array([number(r,metric) for r in rr]);
                    if not np.isfinite(v).all(): continue
                    labels.append(name); means.append(v.mean()); errors.append(0 if baseline else v.std(ddof=1))
                if not labels: continue
                fig,ax=plt.subplots(figsize=(7,4)); ax.bar(range(len(labels)),means,yerr=errors,capsize=3); ax.set_xticks(range(len(labels)),labels,rotation=25,ha='right'); ax.set_ylabel(metric.replace('_at_10','@10').upper()); save(fig,out/f'{task}_{split}_{metric}')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--results',type=Path,default=Path('results')); ap.add_argument('--final',type=Path,default=Path('results/final_training')); ap.add_argument('--evaluation',type=Path,default=Path('results/final_evaluation/evaluation.csv')); ap.add_argument('--output',type=Path,default=Path('figures')); ap.add_argument('--stage',choices=('all','tuning','10','11'),default='all'); args=ap.parse_args()
    if args.stage in ('all','tuning'):
        heatmaps(args.results,args.output/'regularization'); sensitivities(args.results,args.output/'sensitivity'); archived(args.results,args.output/'archived')
    if args.stage in ('all','10'): final_plots(args.final,args.output/'section10')
    if args.stage in ('all','11'): evaluation_plots(args.evaluation,args.output/'section11')

if __name__=='__main__': main()
