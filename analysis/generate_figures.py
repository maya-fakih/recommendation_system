"""Generate reproducible learning curves and summary tables from archived runs."""
import json
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
REPORT = ROOT / "reports"
OUT.mkdir(exist_ok=True)
REPORT.mkdir(exist_ok=True)
groups = defaultdict(list)
for base in ("local_results/sam", "results/sgd"):
    for path in sorted((ROOT / base).rglob("*.json")):
        if path.name == "summary.json" or "smoke" in path.parts:
            continue
        run = json.loads(path.read_text())
        if not isinstance(run, dict) or run.get("failure") or not run.get("checkpoints") or not run.get("selected"):
            continue
        groups[str(path.parent.relative_to(ROOT)).removesuffix("/training_data")].append(run)
groups = {k:v for k,v in groups.items() if len(v)==3 and {r.get("seed") for r in v}=={616,617,618}}
if not groups:
    print("No complete three-seed groups; audit will still run.")

def export(fig, stem):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

def value(c, field):
    if field == "ndcg":
        return c["validation"]["ndcg_at_10"]
    if field == "gap":
        return c["validation_loss"] - c["train_loss"]
    return c[field]

rows = []
for group, runs in sorted(groups.items()):
    stem = group.replace("/", "__")
    for r in runs:
        c = r["selected"]
        rows.append(dict(configuration=group, seed=r["seed"],
                         epoch=c["data_passes"], work=c["gradient_work"],
                         seconds=c["elapsed_seconds"], train_loss=c["train_loss"],
                         validation_loss=c["validation_loss"], gap=value(c,"gap"),
                         penalty=c["penalty"], ndcg=value(c,"ndcg"),
                         recall=c["validation"]["recall_at_10"]))
    for axis, fields, suffix in (
        ("gradient_work", ("train_loss", "validation_loss"), "loss"),
        ("gradient_work", ("gap",), "gap"),
        ("gradient_work", ("ndcg",), "ndcg"),
        ("elapsed_seconds", ("ndcg",), "ndcg_time"),
    ):
        fig, ax = plt.subplots(figsize=(6.4, 4))
        for field in fields:
            curves = [(np.array([c[axis] for c in r["checkpoints"]]),
                       np.array([value(c,field) for c in r["checkpoints"]])) for r in runs]
            lo = max(x[0] for x,y in curves)
            hi = min(x[-1] for x,y in curves)
            if hi < lo:
                raise ValueError(f"No common monitoring interval: {group}")
            grid = np.unique(np.concatenate([x[(x>=lo)&(x<=hi)] for x,y in curves]))
            ys = np.array([np.interp(grid,x,y) for x,y in curves])
            mean = ys.mean(axis=0)
            sd = ys.std(axis=0,ddof=1) if len(ys)>1 else np.zeros_like(mean)
            line, = ax.plot(grid,mean,label=field.replace("_"," "))
            ax.fill_between(grid,mean-sd,mean+sd,color=line.get_color(),alpha=.15)
            ax.scatter([r["selected"][axis] for r in runs],
                       [value(r["selected"],field) for r in runs],
                       color=line.get_color(),marker="x",s=24)
        ax.set_xlabel(axis.replace("_"," "))
        ax.set_ylabel("NDCG@10" if fields==("ndcg",) else "Data loss" if suffix=="loss" else "Validation minus training loss")
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
        export(fig,stem+"__"+suffix)

with (REPORT/"selected_checkpoints.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ["configuration"])
    w.writeheader()
    w.writerows(rows)
summary=[]
for group in sorted(groups):
    rr=[r for r in rows if r["configuration"]==group]
    row={"configuration":group,"runs":len(rr)}
    for key in ("epoch","work","seconds","train_loss","validation_loss","gap","penalty","ndcg","recall"):
        vals=[r[key] for r in rr]
        row[key+"_mean"]=float(np.mean(vals))
        row[key+"_sd"]=float(np.std(vals,ddof=1)) if len(vals)>1 else ""
    summary.append(row)
summary.sort(key=lambda r:-r["ndcg_mean"])
with (REPORT/"selected_summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]) if summary else ["configuration"])
    w.writeheader()
    w.writerows(summary)
# Compare schedules in the decay experiment, when present.
decay=[r for r in summary if "/decay/" in r["configuration"]]
if decay:
    labels=[r["configuration"].split("/")[-1] for r in decay]
    x=np.arange(len(decay))
    fig,ax=plt.subplots(figsize=(8,4))
    ax.bar(x-.18,[r["train_loss_mean"] for r in decay],.36,label="Training")
    ax.bar(x+.18,[r["validation_loss_mean"] for r in decay],.36,label="Validation")
    ax.set_xticks(x,labels,rotation=30,ha="right")
    ax.set_ylabel("Selected checkpoint data loss")
    ax.legend(frameon=False)
    export(fig,"decay_loss_comparison")
    fig,ax=plt.subplots(figsize=(8,4))
    ax.bar(x,[r["ndcg_mean"] for r in decay],yerr=[r["ndcg_sd"] or 0 for r in decay],capsize=3)
    ax.set_xticks(x,labels,rotation=30,ha="right")
    ax.set_ylabel("Selected NDCG@10")
    export(fig,"decay_ndcg_comparison")
print(f"Processed {len(rows)} runs in {len(groups)} configurations.")


# Cross-configuration evidence and audit (no training or test-set selection).
import re
from collections import Counter
AUDIT = REPORT / "run_audit.csv"
audit = []
for base in ("local_results/sam", "results/sgd"):
    for p in sorted((ROOT / base).rglob("*.json")):
        if p.name == "summary.json":
            continue
        try:
            r = json.loads(p.read_text())
            if not isinstance(r, dict) or "seed" not in r:
                continue
            c = r.get("selected") or {}
            last = (r.get("checkpoints") or [{}])[-1]
            group = str(p.parent.relative_to(ROOT)).removesuffix("/training_data")
            opt = r.get("optimizer_settings") or {}
            settings = r.get("settings") or {}
            diag = r.get("diagnostics") or []
            tail = next((d[2] for d in reversed(diag) if isinstance(d, (list, tuple)) and len(d)>2 and isinstance(d[2],dict) and "loss_work" in d[2]), {})
            row = dict(configuration=group, file=str(p.relative_to(ROOT)), seed=r["seed"],
                       status="failed" if r.get("failure") else "selected" if c else "missing_checkpoint",
                       failure=r.get("failure"), smoke="smoke" in p.parts,
                       learning_rate=opt.get("learning_rate"), radius=opt.get("radius"),
                       lambda_f=settings.get("lambda_f"), lambda_w=settings.get("lambda_w"),
                       optimizer_settings=json.dumps(opt,sort_keys=True), settings=json.dumps(settings,sort_keys=True),
                       total_seconds=r.get("elapsed_seconds"), total_work=r.get("gradient_work"),
                       loss_work=tail.get("loss_work"), rejected_steps=tail.get("rejected_steps"),
                       selected_work=c.get("gradient_work"), selected_seconds=c.get("elapsed_seconds"),
                       selected_ndcg=c.get("validation",{}).get("ndcg_at_10"),
                       selected_recall=c.get("validation",{}).get("recall_at_10"),
                       selected_train_loss=c.get("train_loss"), selected_validation_loss=c.get("validation_loss"),
                       final_work=last.get("gradient_work"), final_ndcg=last.get("validation",{}).get("ndcg_at_10"),
                       final_train_loss=last.get("train_loss"), final_validation_loss=last.get("validation_loss"))
            audit.append(row)
            if not row["smoke"] and diag:
                points=[(d[1],d[2]["learning_rate"]) for d in diag if isinstance(d,(list,tuple)) and len(d)>2 and isinstance(d[2],dict) and "learning_rate" in d[2]]
                if points:
                    fig,ax=plt.subplots(figsize=(6.4,4))
                    ax.plot(*zip(*points),lw=.6)
                    ax.set(xlabel="Updates",ylabel="Reported learning rate")
                    export(fig,group.replace("/","__")+"__seed"+str(r["seed"])+"__learning_rate")
        except (ValueError,TypeError,KeyError) as e:
            print(f"Unreadable run {p}: {e}")
            audit.append(dict(configuration=str(p.parent.relative_to(ROOT)),file=str(p.relative_to(ROOT)),status="parse_error",failure=str(e)))
def write_rows(path, data):
    if not data: return
    keys=list(dict.fromkeys(k for r in data for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(data)
write_rows(AUDIT,audit)
by_group=defaultdict(list)
for r in audit:
    if not r.get("smoke"): by_group[r["configuration"]].append(r)
coverage=[]
valid=[]
for group, rr in sorted(by_group.items()):
    counts=Counter(r.get("seed") for r in rr)
    complete=counts==Counter({616:1,617:1,618:1}) and all(r["status"]=="selected" for r in rr)
    row=dict(configuration=group,complete_three_seed=complete,seeds=str(dict(counts)),failed=sum(r["status"]!="selected" for r in rr),total_seconds=sum(r.get("total_seconds") or 0 for r in rr))
    for key in ("selected_ndcg","selected_recall","selected_train_loss","selected_validation_loss","selected_work","selected_seconds","final_ndcg","final_train_loss","final_validation_loss","loss_work","rejected_steps"):
        vals=[r.get(key) for r in rr]
        if complete and all(v is not None and np.isfinite(v) for v in vals):
            row[key+"_mean"]=float(np.mean(vals));row[key+"_sd"]=float(np.std(vals,ddof=1))
    coverage.append(row)
    if complete: valid.extend(rr)
write_rows(REPORT/"configuration_audit.csv",coverage)
for xkey,ykey,stem in (("selected_train_loss","selected_ndcg","fit_vs_ranking"),("gap","selected_ndcg","gap_vs_ranking"),("selected_seconds","selected_ndcg","runtime_vs_ranking"),("selected_work","selected_ndcg","work_vs_ranking"),("selected_ndcg","final_ndcg","selected_vs_final_ndcg"),("selected_train_loss","final_train_loss","selected_vs_final_loss")):
    pairs=[]
    for r in valid:
        x=(r["selected_validation_loss"]-r["selected_train_loss"]) if xkey=="gap" else r.get(xkey)
        y=r.get(ykey)
        if x is not None and y is not None: pairs.append((x,y))
    if pairs:
        fig,ax=plt.subplots(figsize=(6.4,4));ax.scatter(*zip(*pairs),alpha=.65)
        if stem.startswith("selected_vs_final"):
            lo=min(min(p) for p in pairs);hi=max(max(p) for p in pairs);ax.plot([lo,hi],[lo,hi],"--",color="gray")
        ax.set(xlabel=xkey.replace("_"," "),ylabel=ykey.replace("_"," "));ax.grid(alpha=.2);export(fig,stem)
# Sensitivity curves stratified by regularization and experimental stage.
for variable in ("learning_rate","radius"):
    series=defaultdict(list)
    for group, rr in by_group.items():
        if len(rr)!=3 or not all(r["status"]=="selected" for r in rr) or {r.get("seed") for r in rr}!={616,617,618}: continue
        r=rr[0]; x=r.get(variable)
        if not isinstance(x,(int,float)) or x<=0: continue
        opt=json.loads(r["optimizer_settings"])
        mode=(opt.get("line_search") or {}).get("mode","disabled") if isinstance(opt.get("line_search"),dict) else "disabled"
        if variable=="learning_rate" and mode!="disabled": continue
        stage=group.split("/")[-2]
        if variable=="radius" and stage.startswith("radius_"): stage="radius sweep"
        key=(stage,r.get("lambda_f"),r.get("lambda_w"),r.get("radius") if variable=="learning_rate" else r.get("learning_rate"))
        vals=[v["selected_ndcg"] for v in rr]
        if all(v is not None for v in vals): series[key].append((x,np.mean(vals),np.std(vals,ddof=1)))
    if series:
        fig,ax=plt.subplots(figsize=(8,5))
        for key, points in sorted(series.items(),key=lambda t:str(t[0])):
            points.sort();x,y,e=zip(*points);ax.errorbar(x,y,yerr=e,marker="o",capsize=3,label=str(key))
        ax.set(xscale="log",xlabel=variable.replace("_"," "),ylabel="Selected validation NDCG@10");ax.legend(fontsize=7,frameon=False);export(fig,variable+"_sensitivity")
print(f"Audit: {len(audit)} runs; {sum(r['complete_three_seed'] for r in coverage)} complete three-seed configurations.")
