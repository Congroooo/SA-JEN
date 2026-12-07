"""Redraw late-session REVE kernel-weight sensitivity from the paper's aggregate CSV."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from matched_sessions import DATA, MODEL_LABELS, MODELS, OUT, ROOT, mpl, plt
from panel_checks import require_matplotlib_panel_alignment


BLUE, INK, GRAY = '#2a6792', '#223143', '#687681'
DATASET_COLORS = (BLUE, '#227d74', '#ab583b')
DEFICIT_RAMPS = (
    (BLUE, '#76a7c7', '#d3e2ec', '#f5f7fa'),
    ('#227d74', '#70aea4', '#cee6e0', '#f4f8f7'),
    ('#ab583b', '#d6987f', '#efddd4', '#fbf6f3'),
)






def pct(value):
    return format(Decimal(f'{value:.10f}').quantize(Decimal('.01'),rounding=ROUND_HALF_UP),'f')


def dataset_curves(ax, weights, averages, peak, overall):
    fig = ax.figure
    left, right = ax.get_position().x0, ax.get_position().x1
    fig.text(left, .954, 'a  Late-session accuracy by dataset', fontsize=9, fontweight='bold')
    fig.text(right, .954, f'Shared weight: {weights[peak]}%  |  Overall mean ACC: {pct(overall[peak])}%',
             ha='right', fontsize=8.3, fontweight='bold')
    ax.set_ylim(60, 82)
    ax.set_yticks([60,65,70,75,80])
    ax.axvline(weights[peak],color='#a2abb4',lw=.85,ls=(0,(3,2)),zorder=1)
    ax.get_xticklabels()[peak].set_fontweight('bold')
    for i,(ds,color,marker) in enumerate(zip(DATA,DATASET_COLORS,('o','s','^'),strict=True)):
        y = averages[i]
        ax.plot(weights,y,label=ds,color=color,lw=1.45,marker=marker,ms=3.1,mew=.55,
                mec='white',zorder=3)
        ax.plot(weights[[0,-1]],y[[0,-1]],marker,ls='none',ms=4,mew=.85,
                mfc='white',mec=color,zorder=4)
        ax.plot(weights[peak],y[peak],'D',color=color,ms=4.8 if i == 0 else 3.25,
                mew=.55,mec='white',zorder=5)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.034),ncol=3,frameon=False,
              borderaxespad=0,handlelength=1.55,handletextpad=.45,columnspacing=1.5)
    ax.text(1,1.049,'Mean across six backbones',transform=ax.transAxes,
            ha='right',va='bottom',color=GRAY,fontsize=7)




def released_values(path):
    weights = np.array([0,25,40,50,60,75,100])
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    index = {(r['dataset'], r['backbone'], int(r['reve_weight_pct'])): float(r['acc_pct']) for r in rows}
    if len(rows) != len(index) or len(index) != len(DATA)*len(MODELS)*len(weights):
        raise ValueError('Incomplete or duplicate sensitivity grid')
    values = np.array([[[index[ds, model, w] for w in weights] for model in MODELS] for ds in DATA])
    counts = {ds: {int(r['n']) for r in rows if r['dataset'] == ds} for ds in DATA}
    if any(len(n) != 1 for n in counts.values()):
        raise ValueError('Inconsistent cohort sizes in sensitivity grid')
    return weights, values, {ds: n.pop() for ds, n in counts.items()}


def main(from_csv):
    weights, values, counts = released_values(from_csv)
    assert values.shape == (3,6,7)
    averages = values.mean(axis=1)
    overall = averages.mean(axis=0)
    peak = int(overall.argmax())
    assert weights[peak] == 75 and (overall[peak] > np.delete(overall,peak)).all()
    deficit = values.max(axis=2,keepdims=True)-values
    np.testing.assert_allclose(deficit.min(axis=2),0,rtol=0,atol=1e-10)

    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'font.size':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
        'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
        'svg.fonttype':'none','pdf.fonttype':42})
    fig = plt.figure(figsize=(7.22,4.12))
    gs = fig.add_gridspec(2,3,left=.147,right=.976,bottom=.231,
                          top=.864,height_ratios=(1.23,1),hspace=.73,wspace=.14)
    ax = fig.add_subplot(gs[0,:])
    ax.set_ylabel('Mean ACC (%)',labelpad=5)
    ax.set_xlabel('REVE kernel weight (%)',labelpad=3)
    ax.set_xlim(-3,103)
    ax.set_xticks(weights)
    ax.grid(axis='y',color='#e8eff4',linewidth=.62)
    ax.tick_params(length=2.4)
    dataset_curves(ax, weights, averages, peak, overall)

    norm = Normalize(vmin=0,vmax=4,clip=True)
    images = []
    for i,ds in enumerate(DATA):
        hm = fig.add_subplot(gs[1,i])
        color = DATASET_COLORS[i]
        cmap = LinearSegmentedColormap.from_list('weight_deficit',DEFICIT_RAMPS[i])
        n = counts[ds]
        hm.set_title(f'{chr(98+i)}  {ds}  (n = {n})',loc='left',fontsize=8.5,fontweight='bold',pad=14)
        hm.text(.0,1.033,f'75% weight: {pct(averages[i,peak])}% mean ACC',
                transform=hm.transAxes,fontsize=7.1,color=color,ha='left',va='bottom')
        m = hm.pcolormesh(np.arange(len(weights)+1)-.5,np.arange(len(MODELS)+1)-.5,
                          deficit[i],cmap=cmap,norm=norm,edgecolors='white',linewidth=.45)
        images.append(m)
        hm.set_xlim(-.5,len(weights)-.5)
        hm.set_ylim(len(MODELS)-.5,-.5)
        hm.set_xticks(range(len(weights)),weights)
        hm.set_xlabel('REVE kernel weight (%)',labelpad=3)
        hm.set_yticks(range(len(MODELS)),MODEL_LABELS if not i else ['']*len(MODELS))
        hm.tick_params(length=0,pad=3)
        hm.spines[['left','bottom']].set_visible(False)
        hm.add_patch(Rectangle((peak-.48,-.48),.96,len(MODELS)-.04,fill=False,
                               lw=1.15,edgecolor=INK,zorder=3,clip_on=False))
        hm.get_xticklabels()[peak].set_fontweight('bold')
        hm.get_xticklabels()[peak].set_color(color)
    colorbar_axes = []
    for image in images:
        pos = image.axes.get_position()
        geometry = [pos.x0+.10*pos.width,.092,.80*pos.width,.016]
        cax = fig.add_axes(geometry)
        colorbar_axes.append(cax)
        cb = fig.colorbar(image,cax=cax,orientation='horizontal',ticks=[0,1,2,3,4])
        cb.set_ticklabels(['0','1','2','3','4+'])
        cb.ax.tick_params(labelsize=7,length=2,pad=2)
        cb.outline.set_linewidth(.45)
    fig.text(.5615,.019,'ACC below row maximum (pp)  |  Common scale',ha='center',fontsize=7)
    stem = 'branch_weight_sensitivity'
    require_matplotlib_panel_alignment(fig,strict=True,json_out=OUT/f'{stem}.alignment.json',
                                       exclude_axes=colorbar_axes)
    fig.savefig(OUT/f'{stem}.pdf')
    fig.savefig(OUT/f'{stem}.svg')
    fig.savefig(OUT/f'{stem}.png',dpi=600)
    plt.close(fig)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-csv', type=Path, default=ROOT/'data/branch_weight_sweep.csv')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.output_dir is not None:
        OUT = args.output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    main(args.from_csv)
