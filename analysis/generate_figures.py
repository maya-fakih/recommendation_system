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
        if not isinstance(run, dict) or not run.get("checkpoints") or not run.get("selected"):
            continue
        groups[str(path.parent.relative_to(ROOT))].append(run)
if not groups:
    raise SystemExit("No valid run histories found")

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
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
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
    w=csv.DictWriter(f,fieldnames=list(summary[0]))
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
