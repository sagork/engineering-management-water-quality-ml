from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

COLORS = {"Low":"#0072B2", "Moderate":"#E69F00", "High":"#D55E00"}

def setup():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.linewidth":.8, "savefig.bbox":"tight"})

def save(path):
    plt.tight_layout(); plt.savefig(path, dpi=400, facecolor="white"); plt.close()

def plot_class_distribution(df, target, path):
    setup(); order=["Low","Moderate","High"]; vc=df[target].value_counts().reindex(order)
    plt.figure(figsize=(5.5,4)); plt.bar(order,vc,color=[COLORS[x] for x in order]); plt.yscale("log"); plt.xlabel("Risk class"); plt.ylabel("Observations (log scale)"); save(path)

def plot_temporal(df, target, path):
    setup(); m=pd.crosstab(df["Year"],df[target],normalize="index").reindex(columns=["Low","Moderate","High"])*100
    plt.figure(figsize=(7,4.2))
    for c in m: plt.plot(m.index,m[c],marker="o",label=c,color=COLORS[c])
    plt.xlabel("Year");plt.ylabel("Share of observations (%)");plt.legend(frameon=False);save(path)

def plot_benchmark(table, path):
    setup(); z=table.sort_values("macro_f1"); colors=["#009E73" if x=="LightGBM" else "#0072B2" for x in z.model]
    plt.figure(figsize=(7,5));plt.barh(z.model,z.macro_f1,color=colors);plt.xlabel("Validation macro-F1");plt.xlim(0,1.05);save(path)

def plot_scenarios(table,path):
    setup();plt.figure(figsize=(6.5,4.2));bars=plt.bar(table.scenario,table.macro_f1,color=["#0072B2","#E69F00","#D55E00"]);plt.ylabel("Temporal-test macro-F1");plt.ylim(0,1.05);plt.xticks(rotation=15,ha="right")
    for b,v in zip(bars,table.macro_f1):plt.text(b.get_x()+b.get_width()/2,v+.02,f"{v:.3f}",ha="center")
    save(path)

def plot_confusion(y,pred,path):
    setup();classes=["Low","Moderate","High"];cm=confusion_matrix(y,pred,labels=classes)
    plt.figure(figsize=(4.5,4));im=plt.imshow(cm,cmap="Blues");plt.colorbar(im,label="Observations");plt.xticks(range(3),classes);plt.yticks(range(3),classes);plt.xlabel("Predicted");plt.ylabel("Observed")
    for i in range(3):
        for j in range(3):plt.text(j,i,f"{cm[i,j]:,}",ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    save(path)

def plot_reliability(bins,path):
    setup();plt.figure(figsize=(4.5,4));plt.plot([0,1],[0,1],"--",color="gray");plt.plot(bins.mean_predicted_probability,bins.observed_frequency,"o-",color="#0072B2");plt.xlabel("Predicted probability");plt.ylabel("Observed frequency");save(path)

def plot_pareto(table,path):
    setup();plt.figure(figsize=(6.3,4.4));plt.plot(table.burden*100,table.macro_f1,"o-",color="#0072B2");p=table[table.pareto];plt.scatter(p.burden*100,p.macro_f1,color="#D55E00",s=50,label="Pareto optimal");plt.xlabel("Relative monitoring burden (%)");plt.ylabel("Validation macro-F1");plt.legend(frameon=False);save(path)
