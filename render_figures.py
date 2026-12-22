"""Render the article figures from independently generated numerical series."""
import argparse
import json
import os
import sys
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
def _offline(event, args):
    if event.startswith('socket.'):
        raise RuntimeError('Figure rendering is offline')
sys.addaudithook(_offline)
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.ticker import FuncFormatter


ink="#142C40"
teal="#00695F"
ochre="#A04E20"
gray="#516473"
grid="#D2DBE0"
plt.rcParams.update({"font.size":8.3,"font.family":"DejaVu Sans","axes.edgecolor":gray,
                     "text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,
                     "pdf.fonttype":42,"mathtext.fontset":"dejavusans","axes.linewidth":.55,
                     "xtick.major.width":.5,"ytick.major.width":.5})
def canvas(height):
    return plt.figure(figsize=(345.8/72,height/72))
def save(base, fig, n):
    fig.savefig(base/f'Fig{n}.pdf',metadata={'CreationDate':None,'Title':f'Figure {n}'})
    plt.close(fig)
def box(ax,x,y,w,h,txt,fill="#FFFFFF",edge=gray,fs=8.35,bold=False):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=edge,lw=.8))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,linespacing=1.24,
            fontweight="bold" if bold else "normal")
def arrow(ax,x0,y0,x1,y1):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle="-|>",mutation_scale=8,
                                lw=.86,color=gray,shrinkA=0,shrinkB=1))
def method(base):
    fig=canvas(245)
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,346),ylim=(245,0))
    ax.axis('off')
    for x,lab in [(83,"Field model"),(263,"Genomic model")]:
        ax.text(x,10,lab,fontsize=9,fontweight='bold',va="center",ha="center")
        arrow(ax,x,51,x,65)
        arrow(ax,x,104,x,118)
        arrow(ax,x,154,x,168)
    box(ax,2,20,162,31,"Relative yield, yield rank,\nheight and days to heading")
    box(ax,182,20,162,31,"Marker profile and recovery\nrelative to the training trial mean")
    box(ax,2,65,162,39,"Fit gradient boosting to\nmeasured recovery.\nPredict each test entry.",fill="#F1F5F8")
    box(ax,182,65,162,39,"Fit weighted genomic ridge\nto line deviations.\nScore each test genotype.",fill="#F1F5F8")
    box(ax,2,118,162,36,"Average the predictions\nwithin the test group.")
    box(ax,182,118,162,36,"Subtract the group mean\nof the genomic scores.")
    box(ax,2,168,162,23,r"Group mean  $L_c$",fill="#E0EFED",edge=teal,bold=True)
    box(ax,182,168,162,23,r"Line deviation  $q_{g(i)}-\bar{q}_c$",fill="#E0EFED",edge=teal,bold=True)
    for x in (83,263):
        arrow(ax,x,191,x,209)
    box(ax,42,209,262,32,"Predicted head rice recovery\n"+r"$\widehat{y}_i=L_c+q_{g(i)}-\bar{q}_c$",edge=ink,fill="#F0F4F7",fs=9)
    save(base, fig, 1)
def format_axis(ax):
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=4)
    ax.tick_params(axis='x',length=2.5,pad=3,labelsize=7.7)
    ax.grid(axis='x',color=grid,lw=.48)
    ax.axvline(0,color=gray,lw=.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:"0" if abs(v)<1e-7 else f"{v:g}".replace("-","−")))
def paired_changes(base, series):
    years=["2017","2018","2019","2020","Fold 1","Fold 2","Fold 3","Fold 4","Fold 5"]
    y=np.array([9,8,7,6,4.65,3.65,2.65,1.65,.65])
    drho = np.asarray(series["drho"], dtype=float)
    dc = np.asarray(series["dc"], dtype=float)
    fig=canvas(213)
    for j,(values,label,xticks,limits) in enumerate([
            (drho,"(a)  Gain in rank correlation",[0,.2,.4,.6],[-.09,.75]),
            (dc,"(b)  Centered error reduction (pp)",[0,.25,.5,.75,1],[-.10,1.04])]):
        ax=fig.add_axes([.126+.46*j,.115,.394,.765])
        format_axis(ax)
        ax.set(xlim=limits,ylim=(.1,9.55),xticks=xticks,yticks=y,yticklabels=years if j==0 else ['']*9)
        ax.set_title(label,fontsize=7.5,pad=8,fontweight="bold")
        ax.axhline(5.35,color=grid,lw=.7)
        for yi,vi in zip(y,values):
            col=teal if yi>5 else ochre
            ax.plot([0,vi],[yi,yi],lw=1.45,color=col)
            ax.plot(vi,yi,marker='o' if yi>5 else 's',ms=4.3,color=col)
    save(base, fig, 2)
def ranks(base, series):
    methods=["Centered ridge","MLP","Extra Trees","Random forest","HGB","TabM","RealMLP-TD","xRFM"]
    later = np.asarray(series["later"], dtype=float)
    later3 = np.asarray(series["later3"], dtype=float)
    hist = np.asarray(series["hist"], dtype=float)
    hist3 = np.asarray(series["hist3"], dtype=float)
    fig=canvas(222)
    for j,(allrows,subset,title) in enumerate([(later,later3,"(a)  Later years"),(hist,hist3,"(b)  Historical")]):
        ax=fig.add_axes([.213+.404*j,.225,.365,.672])
        format_axis(ax)
        ax.set(xlim=(-.106,.393),ylim=(-.57,7.57),xticks=[-.1,0,.1,.2,.3],yticks=range(7,-1,-1),
               yticklabels=methods if j==0 else [""]*8)
        ax.set_title(title,fontsize=8.5,fontweight='bold',pad=6)
        ax.tick_params(axis='y',labelsize=7.9)
        if j==0:ax.get_yticklabels()[0].set_weight('bold')
        ax.axhline(6.5,color=grid,lw=.6)
        for a,b,y in zip(allrows,subset,range(7,-1,-1)):
            ax.plot([a,b],[y,y],color='#8C9AA2',lw=1.0,zorder=2)
        ax.plot(allrows,range(7,-1,-1),'o',label='All defined groups',ms=5.35,color=teal,zorder=3)
        ax.plot(subset,range(7,-1,-1),'D',label='At least three genotypes',ms=3.5,
                markeredgewidth=1.0,markerfacecolor='white',markeredgecolor=ochre,zorder=4)
    fig.text(.596,.092,"Mean within-group Spearman correlation",ha='center',fontsize=8)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,
               handletextpad=.25,fontsize=7.9,borderaxespad=.05)
    save(base, fig, 3)
def decomposition(base, series):
    fig=canvas(192)
    ax=fig.add_axes([.27,.281,.705,.69])
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='x',lw=.45,color=grid)
    ax.set_axisbelow(True)
    y=[5.65,4.65,3.65,2.05,1.05,.05]
    ax.set(xlim=(0,40),ylim=(-.65,6.3),xticks=[0,10,20,30,40],yticks=y,yticklabels=['Mean only','Raw ridge','Centered ridge']*2)
    ax.tick_params(axis='y',length=0,pad=4,labelsize=7.8)
    ax.tick_params(axis='x',length=2.5,pad=3,labelsize=7.5)
    ax.axhline(2.85,color=grid,lw=.75)
    means = np.asarray(series["means"], dtype=float)
    var = np.asarray(series["var"], dtype=float)
    ax.barh(y,means,.75,label="Squared error in group mean",color="#384F67")
    ax.barh(y,var,.75,left=means,label="Within-group variance",color="#91D6C8")
    for idx,(yi,m,v) in enumerate(zip(y,means,var)):
        ax.text(m*.5,yi,f"{m:.2f}",ha="center",va="center",color='white',fontsize=7.8)
        ax.text(m+v*.5,yi,f"{v:.2f}",ha="center",va="center",color=ink,fontsize=7.4)
        if idx%3==2:ax.get_yticklabels()[idx].set_weight('bold')
    for yi,l in [(.797,"Later years"),(.406,"Historical")]:
        fig.text(.021,yi,l,ha='center',va='center',rotation=90,fontweight='bold',fontsize=7.7)
    fig.text(.611,.118,"Mean squared error (pp²)",fontsize=8,ha="center")
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,
               handlelength=1.5,handletextpad=.5,fontsize=8,borderaxespad=.12)
    save(base, fig, 4)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path, help="Scorer-generated figure_data.json")
    parser.add_argument("output", type=Path, help="Directory for Fig1.pdf to Fig4.pdf")
    args = parser.parse_args()
    series = json.loads(args.series.read_text(encoding="utf-8"))
    sizes = dict(drho=9, dc=9, later=8, later3=8, hist=8, hist3=8, means=6, var=6)
    if set(series) != set(sizes):
        raise ValueError("Missing or unexpected figure series")
    for label, size in sizes.items():
        values = np.asarray(series[label], dtype=float)
        if values.shape != (size,) or not np.all(np.isfinite(values)):
            raise ValueError(f"Invalid values for {label}")
    args.output.mkdir(parents=True, exist_ok=True)
    method(args.output)
    paired_changes(args.output, series)
    ranks(args.output, series)
    decomposition(args.output, series)

if __name__ == "__main__":
    main()
