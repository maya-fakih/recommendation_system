"""Sequential BCD tuning; run as recommendation_system.tuning.tune_bcd."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

from ..data import load_data
from ..model import HybridMatrixFactorization
from ..objective import PairwiseObjective
from ..experiments import run
from ..persistence import checkpoint_record, long_path
from ..evaluation import evaluate
from ..optimizers.BCD import (BlockCoordinateDescent, gradient_descent_optimizer,
                              armijo_gradient_descent_optimizer)
from ..optimizers.newton import newton

SEEDS = (616, 617, 618)
N = 5436
SPACES = {'gd': ([.1, 1, 10, 50, 100, 200, 500], [1, 3, 5, 10, 20]),
          'armijo': ([1, 10, 50, 100, 200, 500], [1, 3, 5, 10, 20]),
          'newton': ([.1, .25, .5, .75, 1], [1, 3, 5, 10])}
SOLVERS = {'gd': gradient_descent_optimizer, 'armijo': armijo_gradient_descent_optimizer,
           'newton': newton}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False,
                              default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf8')
    tmp.replace(path)


def table(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def config(solver, step, iterations, qwb_step=None, qwb_iterations=None):
    s = {'learning_rate' if solver == 'gd' else 'alpha_0': step,
         'max_iterations': iterations, 'tolerance': 1e-5}
    if solver != 'gd': s.update(c=1e-4, beta=.5, max_backtracks=50)
    q = dict(s)
    if qwb_step is not None: q['learning_rate' if solver == 'gd' else 'alpha_0'] = qwb_step
    if qwb_iterations is not None: q['max_iterations'] = qwb_iterations
    if solver == 'newton': q.update(cg_tolerance=1e-3, max_cg_iterations=50)
    return {'solver': solver, 'p': s, 'qwb': q}


def identity(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:20]


class MonitoredBCD(BlockCoordinateDescent):
    """Stop at accepted block boundaries, without changing the shared runner."""
    def train(self, objective, initial, triplets, shuffle_rng):
        self.reason = 'safety_max_sweeps'
        best = -math.inf
        best_work = 0
        next_work = N
        history = []
        monitoring = 0.0
        self.extra_monitoring_seconds = 0.0
        self.extra_monitoring_calls = 0
        self.monitoring_history = []
        for state in super().train(objective, initial, triplets, shuffle_rng):
            yield state
            work = objective.gradient_work
            if not getattr(state, 'accepted', True) or work < next_work:
                continue
            start = perf_counter()
            p = state.params
            loss = self.raw.data_loss(p, triplets) + self.raw.penalty(p)
            score = evaluate(self.data, 'ordinary', 'validation',
                             lambda u, ids: self.raw.model.scores(p, u, ids)).ndcg_at_10
            monitoring += perf_counter() - start
            self.extra_monitoring_seconds = monitoring
            self.extra_monitoring_calls += 1
            self.monitoring_history.append((work, monitoring))
            if not np.isfinite([loss, score]).all():
                raise FloatingPointError('Nonfinite stopping diagnostic')
            if score > best:
                best, best_work = score, work
            history.append((work, loss))
            next_work = (work // N + 1) * N
            if work >= self.minimum * N:
                if work - best_work >= self.patience * N:
                    self.reason = 'validation_patience'; return
                window = self.stabilization_window * N
                old = [v for w, v in history if w <= work - window]
                if old and abs(loss-old[-1])/max(1e-12, abs(old[-1])) <= self.stabilization_tolerance and work-best_work >= window:
                    self.reason = 'objective_stabilization'; return


def execute(data, c, seed, lf, lw, args, directory):
    raw = PairwiseObjective(HybridMatrixFactorization(data.Z, data.q_index), lf, lw)
    opt = MonitoredBCD(p_optimizer=SOLVERS[c['solver']], qwb_optimizer=SOLVERS[c['solver']],
                       max_sweeps=args.max_sweeps, p_optimizer_settings=dict(c['p']),
                       qwb_optimizer_settings=dict(c['qwb']))
    opt.raw, opt.data = raw, data
    opt.minimum, opt.patience = args.minimum, args.patience
    opt.stabilization_window = args.stabilization_window
    opt.stabilization_tolerance = args.stabilization_tolerance
    start = perf_counter()
    r = run(opt, raw, data, seed=seed, work_interval=N)
    row = {'id': identity(c), 'solver': c['solver'], 'seed': seed,
           'lambda_f': lf, 'lambda_w': lw, 'success': r.failure is None and r.selected is not None,
           'failure': r.failure or ('No valid checkpoint was selected' if r.selected is None else None),
           'stopping_reason': opt.reason if r.failure is None else 'failure',
           'total_gradient_work': r.gradient_work, 'elapsed_seconds': perf_counter()-start,
           'training_seconds': max(0, r.training_seconds-getattr(opt,'extra_monitoring_seconds',0))}
    keys = ['completed_sweeps', 'accepted_block_updates']
    if c['solver'] == 'newton':
        keys += ['hessian_evaluations', 'hessian_vector_products',
                 'hessian_triplet_work', 'hvp_triplet_work']
    for key in keys:
        row[key] = getattr(r,key,None)
    directory.mkdir(parents=True, exist_ok=True)
    history = []
    for cp in r.checkpoints:
        d = checkpoint_record(cp, r.diagnostics, include_second_order=c['solver'] == 'newton')
        v = d.pop('validation'); d.update(v)
        previous = [seconds for work, seconds in opt.monitoring_history if work < cp.gradient_work]
        d['training_seconds'] = max(0, d['training_seconds'] - (previous[-1] if previous else 0))
        history.append(d)
    table(directory/'checkpoints.csv', history)
    dump(directory/'block_history.json', getattr(r,'block_history',[]))
    if row['success']:
        cp = r.selected
        selected_index = r.checkpoints.index(cp)
        row.update(ndcg=cp.validation.ndcg_at_10, recall=cp.validation.recall_at_10,
                   validation_loss=cp.validation_loss, train_loss=cp.train_loss,
                   generalization_gap=cp.validation_loss-cp.train_loss, penalty=cp.penalty,
                   selected_work=cp.gradient_work, selected_updates=cp.updates,
                   selected_completed_sweeps=cp.completed_sweeps,
                   selected_accepted_block_updates=cp.accepted_block_updates,
                   selected_checkpoint_index=selected_index,
                   selected_training_seconds=history[selected_index]['training_seconds'],
                   selected_elapsed_seconds=cp.elapsed_seconds,
                   run_directory=str(directory))
        np.savez(directory/'selected_parameters.npz', **vars(r.selected_params))
    dump(directory/'result.json', row)
    return row


def load_record(path):
    """Read legacy or current run records without changing the saved files."""
    path = long_path(path)
    row = json.loads(path.read_text(encoding='utf8'))
    row.setdefault('run_directory', str(path.parent))
    if row['success']:
        with (path.parent / 'checkpoints.csv').open(newline='', encoding='utf8') as f:
            history = list(csv.DictReader(f))
        index = next(
            i for i, checkpoint in enumerate(history)
            if int(checkpoint['gradient_work']) == row['selected_work']
        )
        row.setdefault('selected_checkpoint_index', index)
        row.setdefault('selected_updates', int(history[index]['updates']))
        row.setdefault('selected_completed_sweeps', int(history[index]['completed_sweeps']))
        row.setdefault('selected_accepted_block_updates', int(history[index]['accepted_block_updates']))
        row.setdefault('generalization_gap', row['validation_loss'] - row['train_loss'])
        row.setdefault('penalty', float(history[index]['penalty']))
    return row


def summarize(records, configs):
    out = []
    for cid,c in configs.items():
        rows = [r for r in records if r['id']==cid]
        valid = len(rows)==3 and {r['seed'] for r in rows}==set(SEEDS) and all(r['success'] for r in rows)
        d = {'id':cid,'solver':c['solver'],'eligible':valid,'runs':len(rows),
             'failures':sum(not r['success'] for r in rows),'settings':json.dumps(c,sort_keys=True)}
        if valid:
            for key in ('ndcg','recall','train_loss','validation_loss','generalization_gap','penalty','selected_updates','selected_completed_sweeps','selected_accepted_block_updates','selected_work','selected_training_seconds','selected_elapsed_seconds','total_gradient_work','training_seconds','elapsed_seconds'):
                d['mean_'+key]=float(np.mean([r[key] for r in rows]))
                d['std_'+key]=float(np.std([r[key] for r in rows],ddof=1))
        out.append(d)
    return sorted(out,key=lambda r:(not r['eligible'],-r.get('mean_ndcg',0),r.get('mean_validation_loss',math.inf),r['id']))


def modified(c, block, key, value):
    d = json.loads(json.dumps(c))
    d[block][key] = value
    return d


def neighbors(c):
    key = 'learning_rate' if c['solver'] == 'gd' else 'alpha_0'
    step, m = c['p'][key], c['p']['max_iterations']
    for value in [step/2, step/math.sqrt(2), step*math.sqrt(2), step*2]:
        if c['solver'] == 'newton' and value > 1: continue
        d = modified(c, 'p', key, value)
        d['qwb'][key] = value
        yield d
    for value in sorted({max(1,m-2), max(1,m-1), m+1, m+2}):
        d = modified(c, 'p', 'max_iterations', value)
        d['qwb']['max_iterations'] = value
        yield d


def asymmetric(c):
    key = 'learning_rate' if c['solver'] == 'gd' else 'alpha_0'
    for block in ('p', 'qwb'):
        for factor in (.25,.5,2,4):
            value = c[block][key]*factor
            if c['solver'] == 'newton' and value > 1: continue
            yield modified(c, block, key, value)
        m = c[block]['max_iterations']
        for value in sorted({1,max(1,m//2),m*2,m*3}):
            yield modified(c, block, 'max_iterations', value)


def sensitivity(c):
    spaces = {'tolerance':[1e-7,1e-6,1e-5,1e-4,1e-3],
              'c':[1e-4,1e-3,1e-2], 'beta':[.25,.5,.75],
              'max_backtracks':[20,50,100],
              'cg_tolerance':[1e-2,1e-3,1e-4,1e-5],
              'max_cg_iterations':[10,25,50,100]}
    for key, values in spaces.items():
        for value in values:
            d = json.loads(json.dumps(c))
            for block in ('p','qwb'):
                if key in d[block]: d[block][key] = value
            if d != c: yield d
    for block in ('p','qwb'):
        for value in (1e-7,1e-5,1e-3):
            yield modified(c, block, 'tolerance', value)


def main():
    tuning_started = perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--output',type=Path,default=Path('results/bcd_tuning_v2'))
    p.add_argument('--regularization',type=Path,default=Path('results/regularization/extended_grid_analysis/provisional_best_pair.json'))
    p.add_argument('--lambda-f',type=float); p.add_argument('--lambda-w',type=float)
    p.add_argument('--solver',choices=['all',*SOLVERS],default='all')
    p.add_argument('--stage',choices=['all','coarse'],default='all')
    p.add_argument('--resume',action='store_true'); p.add_argument('--smoke-test',action='store_true')
    p.add_argument('--minimum',type=int,default=50); p.add_argument('--patience',type=int,default=50)
    p.add_argument('--max-sweeps',type=int,default=1000)
    p.add_argument('--stabilization-window',type=int,default=20)
    p.add_argument('--stabilization-tolerance',type=float,default=1e-6)
    args=p.parse_args()
    if args.stabilization_window < 1 or not math.isfinite(args.stabilization_tolerance) or args.stabilization_tolerance <= 0:
        p.error('Invalid stabilization settings')
    if args.smoke_test:
        args.max_sweeps=2; args.minimum=1; args.patience=1
        if args.output==Path('results/bcd_tuning_v2'): args.output=Path('results/bcd_smoke_v2')
    if min(args.minimum,args.patience,args.max_sweeps)<1: p.error('Stopping settings must be positive')
    provisional=args.lambda_f is not None or args.lambda_w is not None or args.smoke_test
    if args.lambda_f is not None or args.lambda_w is not None:
        if args.lambda_f is None or args.lambda_w is None: p.error('Supply both penalties')
        lf,lw=args.lambda_f,args.lambda_w
    else:
        pair=json.loads(args.regularization.read_text())
        provisional = pair.get('provisional') is not False or args.smoke_test
        lf,lw=pair['lambda_f'],pair['lambda_w']
    if not all(math.isfinite(v) and v>0 for v in (lf,lw)): p.error('Penalties must be positive and finite')
    print(f'Regularization: lambda_f={lf}, lambda_w={lw}, provisional={provisional}', flush=True)
    data=load_data(args.data,include_test=False)
    if len(data.train_triplets)!=N: raise ValueError('Unexpected training size')
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    manifest={'search_version':2,'stabilization_window':args.stabilization_window,'stabilization_tolerance':args.stabilization_tolerance,'lambda_f':lf,'lambda_w':lw,'provisional':provisional,'seeds':SEEDS,'minimum':args.minimum,'patience':args.patience,'max_sweeps':args.max_sweeps,'monitoring_interval':N,'solver':args.solver,'stage':args.stage,'smoke':args.smoke_test,'spaces':SPACES,'data_hashes':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(args.data.iterdir()) if f.is_file() and 'test' not in f.name.lower()}}
    path=out/'search_configuration.json'
    if any(out.iterdir()):
        if not args.resume or not path.exists() or json.loads(path.read_text())!=json.loads(json.dumps(manifest)): raise ValueError('Output exists; resume requires identical settings')
    dump(path,manifest)
    cost_file = out/'tuning_cost.json'
    previous_cost = (
        json.loads(cost_file.read_text(encoding='utf8'))
        if args.resume and cost_file.is_file() else {}
    )
    previous_tuning_seconds = previous_cost.get('total_tuning_wall_seconds', 0.0)
    records = [load_record(path) for path in long_path(out/'histories').glob('*/*/result.json')] if args.resume else []
    indexed = {(r['id'], r['seed']): r for r in records}
    if len(indexed) != len(records):
        raise ValueError('Duplicate BCD run records in histories')
    if args.resume and (out/'all_runs.csv').is_file():
        with (out/'all_runs.csv').open(newline='', encoding='utf8') as f:
            missing = [(r['id'], int(r['seed'])) for r in csv.DictReader(f)
                       if (r['id'], int(r['seed'])) not in indexed]
        if missing:
            raise ValueError(f'Cannot resume: saved run histories are missing for {missing}')
    configs={}
    history_file = out/'search_history.json'
    decisions = json.loads(history_file.read_text(encoding='utf8')) if args.resume and history_file.is_file() else []
    solvers=list(SOLVERS) if args.solver=='all' else [args.solver]
    def save_cost():
        dump(cost_file, {
            'total_tuning_wall_seconds': previous_tuning_seconds + perf_counter() - tuning_started,
            'previous_tuning_time_unavailable': (
                previous_cost.get('previous_tuning_time_unavailable', False)
                or (args.resume and 'total_tuning_wall_seconds' not in previous_cost)
            ),
            'total_run_elapsed_seconds': sum(r['elapsed_seconds'] for r in records),
            'total_run_training_seconds': sum(r['training_seconds'] for r in records),
            'solvers': [{'solver':s,'runs':sum(r['solver']==s for r in records),
                         'gradient_work':sum(r['total_gradient_work'] for r in records if r['solver']==s),
                         'elapsed_seconds':sum(r['elapsed_seconds'] for r in records if r['solver']==s)}
                        for s in solvers],
        })
    def stage(name,candidates):
        ids=[]
        for c in candidates:
            cid=identity(c)
            if cid in configs: continue
            configs[cid]=c; ids.append(cid)
            configuration_file = out/'histories'/cid/'configuration.json'
            if configuration_file.is_file():
                if json.loads(configuration_file.read_text(encoding='utf8')) != c:
                    raise ValueError(f'Incompatible saved configuration: {configuration_file}')
            else:
                dump(configuration_file,c)
            for seed in SEEDS:
                directory=out/'histories'/cid/str(seed); result=directory/'result.json'
                print(name,cid,c['solver'],seed,flush=True)
                key = (cid, seed)
                if key not in indexed:
                    r=load_record(result) if result.exists() else execute(data,c,seed,lf,lw,args,directory)
                    indexed[key] = r
                    records.append(r)
                table(out/'all_runs.csv',records); save_cost()
            table(out/'configuration_summary.csv',summarize(records,configs))
        decision = {'stage':name,'new_configurations':ids}
        decisions[:] = [d for d in decisions if d['stage'] != name]
        decisions.append(decision)
        dump(history_file,decisions)
    def winners():
        ranked=summarize(records,configs)
        return [configs[next(r['id'] for r in ranked if r['eligible'] and r['solver']==s)] for s in solvers if any(r['eligible'] and r['solver']==s for r in ranked)]
    stage('coarse', [config(s,100 if s!='newton' else 1,1) for s in solvers] if args.smoke_test else [config(s,a,b) for s in solvers for a,b in itertools.product(*SPACES[s])])
    if args.stage=='all' and not args.smoke_test:
        stage('refined',[d for c in winners() for d in neighbors(c)])
        for round_no in range(2):
            candidates=[]
            for c in winners():
                s=c['solver']; key='learning_rate' if s=='gd' else 'alpha_0'; a=c['p'][key]; m=c['p']['max_iterations']
                tested=[d for d in configs.values() if d['solver']==s]; steps=[d['p'][key] for d in tested]; ms=[d['p']['max_iterations'] for d in tested]
                if a==min(steps): candidates.append(config(s,a/2,m))
                if a==max(steps) and s!='newton': candidates.append(config(s,a*2,m))
                if m==max(ms): candidates.append(config(s,a,m*2))
            stage(f'boundary_{round_no+1}',candidates)
        stage('asymmetric',[d for c in winners() for d in asymmetric(c)])
        stage('sensitivity',[d for c in winners() for d in sensitivity(c)])
        stage('asymmetric_refinement',[d for c in winners() for d in asymmetric(c)])
    ranked=summarize(records,configs); table(out/'configuration_summary.csv',ranked)
    eligible=[r for r in ranked if r['eligible']]
    save_cost()
    if not eligible: raise RuntimeError('No stable three-seed configuration; inspect all_runs.csv')
    best=eligible[0]; cid=best['id']; dump(out/'best_configuration.json',{'provisional':provisional or args.stage!='all' or args.solver!='all','configuration':configs[cid],'summary':best,'selected_runs':[r for r in records if r['id']==cid]})
    plots=out/'plots'; plots.mkdir(exist_ok=True)
    for s in solvers:
        solver_rows = [r for r in eligible if r['solver'] == s]
        if not solver_rows:
            continue
        reference = configs[solver_rows[0]['id']]
        for block in ('p', 'qwb', 'both'):
            base_block = 'p' if block == 'both' else block
            for key in reference[base_block]:
                if block == 'both' and (
                    key not in reference['qwb'] or reference['p'][key] != reference['qwb'][key]
                ):
                    continue
                varying = {('p', key), ('qwb', key)} if block == 'both' else {(block, key)}
                values = []
                for row in solver_rows:
                    candidate = configs[row['id']]
                    if (block != 'both' or candidate['p'][key] == candidate['qwb'][key]) and all(
                        candidate[b][k] == reference[b][k]
                        for b in ('p', 'qwb') for k in reference[b]
                        if (b, k) not in varying
                    ):
                        values.append((candidate[base_block][key], row['mean_ndcg'], row['std_ndcg']))
                if len({v[0] for v in values}) < 2:
                    continue
                values.sort()
                fig, ax = plt.subplots()
                ax.errorbar([v[0] for v in values], [v[1] for v in values],
                            yerr=[v[2] for v in values], marker='o', capsize=3)
                ax.set(xlabel=f'{block} {key}', ylabel='Mean validation NDCG@10',
                       title=f'BCD {s}: {block} {key}')
                fig.tight_layout()
                fig.savefig(plots/f'{s}_{block}_{key}.png', dpi=200)
                plt.close(fig)
    save_cost()
    print('Best:',json.dumps(best,indent=2))

if __name__=='__main__': main()
