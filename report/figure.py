from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parent
with (root/'evidence/v090_monthly_progress.csv').open() as f:
    rows=list(csv.DictReader(f))
with (root/'evidence/feasibility_growth_monthly.csv').open() as f:
    rows+=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(9.2,3.15))
groups=[
 ('growth','Earlier growth heuristic','#B45309','--',1.8),
 ('complaint_controller','Guest-aware teacher','#6B7280',':',2.2),
 ('learned_after_01','Greedy evaluation 1','#4378A3','--',1.8),
 ('learned_after_02','Greedy evaluation 2','#087D71','-',2.2)]
for ax,metric,target,ylabel in zip(axes,['guests','rating'],[1500,600],['Guests','Park rating']):
    for key,label,color,style,lw in groups:
        r=[row for row in rows if row['policy']==key]
        ax.plot([int(x['month']) for x in r],[int(x[metric]) for x in r],label=label,color=color,linestyle=style,linewidth=lw)
    ax.axhline(target,color='#303030',linestyle='-.',linewidth=1,label='Scenario threshold')
    ax.set(xlabel='Native months elapsed',ylabel=ylabel,xlim=(1,32),ylim=(0,1600 if metric=='guests' else 1000))
    ax.set_xticks([1,8,16,24,32]);ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.19)
    ax.tick_params(labelsize=9)
fig.subplots_adjust(left=.09,right=.985,top=.97,bottom=.28,wspace=.30)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.015),ncol=3,frameon=False,fontsize=9,handlelength=2.4)
fig.savefig(root/'figures/full_scenario_comparison.png',dpi=250)
