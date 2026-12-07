"""Redraw the matched-query figure from the paper's aggregate CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from panel_checks import require_matplotlib_panel_alignment


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT/'rendered'
MODELS = ('Long', 'IFNet V2', 'EEGNet', 'FBCNet', 'TCFormer', 'EEG Conformer')
MODEL_LABELS = tuple('ADFCNN-derived' if model == 'Long' else model for model in MODELS)
DATA = ('BCIC2A', 'MI4', 'Pan2025')
METRICS = ('same_gain', 'cross_gain', 'gap_reduction')
DISPLAY = {'same_gain':'Within-session gain', 'cross_gain':'Cross-session gain',
           'gap_reduction':'Gap reduction'}
COLORS = ('#687681', '#2a6792', '#8b5e9d')














def paired_from_csv(path):
    """Load released participant-bootstrap summaries, not trial-level predictions."""
    data = {ds: {model: {} for model in MODELS} for ds in DATA}
    evidence = {'dataset_n': {}}
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            ds, model, metric = (row[k] for k in ('dataset', 'task_encoder', 'comparison'))
            metrics = data[ds][model]
            if metric not in METRICS or metric in metrics:
                raise ValueError(f'Unknown or duplicate contrast: {ds}/{model}/{metric}')
            n = int(row['participants'])
            if evidence['dataset_n'].setdefault(ds, [n]) != [n]:
                raise ValueError(f'Inconsistent cohort size: {ds}')
            metrics[metric] = [float(row[k])/100 for k in ('estimate_pp','ci95_low_pp','ci95_high_pp')]
    if not all(set(data[d][m]) == set(METRICS) for d in DATA for m in MODELS):
        raise ValueError('Incomplete matched-query comparison grid')
    return data, evidence


def draw(stem, data, evidence, is_paired):
    models = MODELS
    if is_paired:
        tiers = ((('gap_reduction',COLORS[2],'D',0),),
                 (('cross_gain',COLORS[1],'s',-.22),('same_gain',COLORS[0],'o',.22)))
    else:
        tiers = ((('late_gain',COLORS[1],'o',0),),)
    fig, axes = plt.subplots(len(tiers),3,figsize=(7.22,3.65 if is_paired else 1.98),
                             squeeze=False,gridspec_kw={'height_ratios':(1.05,1.08) if is_paired else (1,)})
    fig.subplots_adjust(left=.155,right=.982,top=.835 if is_paired else .88,
                        bottom=.12 if is_paired else .25,wspace=.19,hspace=.64)
    max_abs = max(abs(100*x) for d in data.values() for m in d.values() for v in m.values() for x in v)
    lim = max(2, int(np.ceil(max_abs)))
    step = 1 if lim <= 3 else (2 if lim <= (8 if is_paired else 6) else 4)
    ticks = np.arange(-(lim//step)*step,lim+1,step)
    for tier,(panel_row,series) in enumerate(zip(axes,tiers,strict=True)):
        for i,(ax,ds) in enumerate(zip(panel_row,DATA,strict=True)):
            for j in range(0,len(models),2):
                ax.axhspan(j-.5,j+.5,fc='#f6f2f7' if is_paired and tier==0 else '#f4f7f9',
                           ec='none',zorder=0)
            ax.axvline(0,color='#8395a4',lw=.75,ls=(0,(3,2)),zorder=1)
            for row,m in enumerate(models):
                for k,color,shape,shift in series:
                    value,low,high = 100*np.asarray(data[ds][m][k])
                    primary = k == 'gap_reduction'
                    ax.errorbar(value,row+shift,xerr=[[value-low],[high-value]],fmt=shape,
                                color=color,ms=4.9 if primary else (3.6 if is_paired else 4),
                                lw=1.05 if primary else .85,capsize=1.9 if is_paired else 1.7,zorder=3)
            ax.set_yticks(range(len(models)),MODEL_LABELS if i==0 else ['']*len(models))
            ax.set_ylim(len(models)-.5,-.5)
            ax.set_xlim(-lim-.12,lim+.12)
            ax.set_xticks(ticks)
            ax.tick_params(axis='y',length=0,pad=5)
            ax.tick_params(axis='x',length=2,pad=2)
            if tier == 0:
                ax.set_title(f'{chr(97+i)}  {ds} (n = {evidence["dataset_n"][ds][0]})',
                             loc='left',fontsize=8.2,fontweight='bold',pad=5)
    xlabel = ('Paired difference (pp)'
              if is_paired else 'Late-session ACC gain: adapted REVE minus original REVE (pp)')
    fig.text(.568,.027 if is_paired else .055,xlabel,ha='center',size=7.1)
    if is_paired:
        fig.text(.155,.947,'Session-gap reduction',fontsize=9.2,fontweight='bold',color=COLORS[2])
        fig.text(.982,.947,'Positive values indicate a smaller gap',ha='right',fontsize=7.3)
        fig.text(.155,.452,'ACC gains by support session',fontsize=8.3,fontweight='bold')
        handles = [Line2D([],[],ls='none',marker=marker,ms=4,color=c,label=DISPLAY[k])
                   for k,c,marker,_ in tiers[1]]
        fig.legend(handles=handles,loc='center right',bbox_to_anchor=(.982,.458),ncol=2,
                   handletextpad=.3,columnspacing=.9,borderaxespad=0)
    require_matplotlib_panel_alignment(fig, strict=True, json_out=OUT/f'{stem}.alignment.json')
    fig.savefig(OUT/f'{stem}.pdf')
    fig.savefig(OUT/f'{stem}.svg')
    fig.savefig(OUT/f'{stem}.png',dpi=600)
    plt.close(fig)
    with (OUT/f'{stem}.csv').open('w',newline='',encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(('dataset','task_encoder','participants','comparison','estimate_pp','ci95_low_pp','ci95_high_pp'))
        for ds in DATA:
            for m in models:
                for k,interval in data[ds][m].items():
                    w.writerow((ds,m,evidence['dataset_n'][ds][0],k,*(100*v for v in interval)))


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-csv', type=Path, default=ROOT/'data/matched_session_effects.csv')
    parser.add_argument('--output-dir', type=Path)
    cmd = parser.parse_args()
    if cmd.output_dir is not None:
        OUT = cmd.output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'font.size':7,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.linewidth':.65,'axes.edgecolor':'#97a5b0','text.color':'#223143','xtick.color':'#354859',
        'ytick.color':'#223143','svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False})
    data, evidence = paired_from_csv(cmd.from_csv)
    draw('matched_session_effects', data, evidence, True)


if __name__ == '__main__':
    main()
