"""Regenerate principal tables/plots from saved public outcomes; never infer."""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,read,output_dir,write_csv,summaries

def reproduce(dest):
    rows,endpoints,slopes,corners=summaries()
    tables=dest/'tables';figures=dest/'figures'
    tables.mkdir(exist_ok=True);figures.mkdir(exist_ok=True)
    for name,data in [('principal_results',rows),('selected_sensitivity',endpoints),('local_slopes',slopes),('joint_corners',corners)]:
        write_csv(tables/(name+'.csv'),data)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    navy='#183447';teal='#007c83';gold='#ad7624'
    fig,(a,b)=plt.subplots(1,2,figsize=(10,3.8),gridspec_kw={'width_ratios':[1.6,1]})
    for i,r in enumerate(rows):
        c=gold if i==0 else teal;y=1-i
        a.errorbar(r['median_ft'],y,xerr=[[r['median_ft']-r['q05_ft']],[r['q95_ft']-r['median_ft']]],fmt='o',capsize=5,color=c,lw=3)
        a.annotate(f"{r['median_ft']:.1f} [{r['q05_ft']:.1f}, {r['q95_ft']:.1f}]",(r['median_ft'],y),xytext=(0,15),textcoords='offset points',ha='center',fontsize=9)
        b.barh(y,100*r['joint_fair_wall_probability'],color=c,height=.32)
        b.text(100*r['joint_fair_wall_probability']+.5,y,f"{100*r['joint_fair_wall_probability']:.2f}%",va='center')
    a.set(yticks=[1,0],yticklabels=['No camera','Nominal roof + cameras'],ylim=(-.6,1.6),xlabel='No-roof ground radius (ft)',xlim=(265,385))
    b.set(yticks=[],ylim=(-.6,1.6),xlabel='Joint fair-wall clearance (%)',xlim=(0,33))
    for ax in [a,b]:ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Conditional results • installed-geometry uncertainty excluded',color=navy,fontsize=13)
    fig.text(.5,.015,'Intervals are separate central 90% intervals; neither result is an unconditional home-run probability.',ha='center',fontsize=9,color=navy)
    fig.tight_layout(rect=(0,.055,1,.94));fig.savefig(figures/'principal_comparison.png',dpi=180);plt.close(fig)

    y=np.arange(len(slopes));labels=[r['label']+(' *' if not r['screen_pass'] else '') for r in slopes]
    fig,(a,b)=plt.subplots(1,2,figsize=(12,6),sharey=True)
    for ax,field,err,title in [(a,'median_ft_per_ft','median_slope_mcse','Median distance slope (ft / ft)'),(b,'clearance_pp_per_ft','clearance_slope_mcse_pp','Clearance slope (percentage points / ft)')]:
        vals=[r[field] for r in slopes];errors=[2*r[err] for r in slopes]
        ax.barh(y,vals,color=teal,alpha=.8);ax.errorbar(vals,y,xerr=errors,fmt='none',ecolor=navy,capsize=2)
        ax.axvline(0,color=navy,lw=.8);ax.set(xlabel=title);ax.grid(axis='x',alpha=.15)
    a.set(yticks=y,yticklabels=labels);a.invert_yaxis()
    fig.suptitle('Hypothetical geometry diagnostics • not deformation bounds',color=navy,fontsize=13)
    fig.text(.5,.02,'Bars show finite-difference slopes; error bars are ±2 Monte Carlo SE. * A selected endpoint fails the overlap screen.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.045,1,.95));fig.savefig(figures/'local_sensitivities.png',dpi=180);plt.close(fig)

    # Cumulative means use chronological iterations within 32 chains.
    with np.load(ROOT/'data/derived/principal_trace.npz',allow_pickle=False) as z:
        group=z['initial_group'];steps=z['trace_steps']-4000
    with np.load(ROOT/'data/derived/principal_validation.npz',allow_pickle=False) as z:o=z['outcomes']
    fig,ax=plt.subplots(figsize=(8,4))
    for j,c in enumerate([teal,'#59a2b6',gold,'#8b679c']):
        v=o[:,group==j,1].mean(axis=1);ax.plot(steps,100*np.cumsum(v)/np.arange(1,len(v)+1),label=f'Start group {j+1}',color=c,lw=1.3)
    ax.axhline(100*o[:,:,1].mean(),color=navy,ls='--',lw=1)
    ax.set(xlabel='Production moves per chain',ylabel='Cumulative joint fair-wall clearance (%)',title='Saved 81-node outcomes • conditional on nominal roof geometry')
    ax.legend(frameon=False,ncol=2);ax.grid(alpha=.15);fig.tight_layout();fig.savefig(figures/'cumulative_clearance.png',dpi=180);plt.close(fig)
    print(f'Wrote 4 CSV tables and 3 original figures to {dest.relative_to(ROOT)}. No inference run.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='build/reproduced');a=p.parse_args();reproduce(output_dir(a.output))
