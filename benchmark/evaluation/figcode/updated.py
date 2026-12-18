"""Numerical review plots. Reads aggregate csvs only. Run from any working directory."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'source' / 'figures'
INK, BLUE, GREEN, LIGHT, GREY = '#18344A', '#3867A0', '#007D60', '#DDE7EB', '#536A78'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9.3,
    'axes.titleweight':'bold','pdf.fonttype':42,'axes.labelcolor':INK,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#9BAFB9','axes.linewidth':.65,'axes.titlecolor':INK,
    'axes.axisbelow':True,'xtick.color':GREY,'ytick.color':INK,'text.color':INK,
    'xtick.major.size':2.8,'ytick.major.size':0,'legend.frameon':False,'legend.fontsize':7.5})
PANEL = ['24Q4','26Q3-258','26Q3-183']
LABEL = ['24Q4', '26Q3 · 258', '26Q3 · 183']
METHODS = ['aac_length','dipeptide_aac_length','pfam_presence','esm2_8m','esm2_35m',
           'esm2_150m','esm2_650m','prott5','prott5_knn','prott5_mlp']
LABELS = ['Amino acids + length','Plus dipeptides','Pfam','ESM-2 8M','ESM-2 35M',
          'ESM-2 150M','ESM-2 650M','ProtT5 ridge','ProtT5 neighbours','ProtT5 neural']
def data(path):
    return pd.read_csv(ROOT / (path + '.csv'))

def title(ax, name, xlab, zero=True):
    ax.set_title(name,loc='left',pad=10)
    ax.set_xlabel(xlab,labelpad=5)
    ax.grid(axis='x',color=LIGHT,lw=.6)
    if zero:
        ax.axvline(0,color=GREY,lw=.8,zorder=1)

def save(f, name):
    OUT.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','png'):
        f.savefig(OUT / (name+'.'+ext),dpi=320,bbox_inches='tight',pad_inches=.065,
                  metadata={'Creator':'Matplotlib','CreationDate':None} if ext=='pdf' else None)
    plt.close(f)

def interval(ax, row, y, color, symbol='o', scale=1):
    pt, left, right = np.asarray(row,dtype=float) * scale
    ax.plot([left,right],[y,y],color=color,lw=1.35,solid_capstyle='round')
    ax.plot(pt,y,marker=symbol,mec='white',mew=.55,ms=5.4,color=color,zorder=4)

def key(ax, entries, xy=(0,1.04)):
    ax.legend(handles=[Line2D([],[],ls='',marker=m,ms=4.5,color=c,label=t)
              for c,m,t in entries],loc='lower left',bbox_to_anchor=xy,
              ncol=len(entries),columnspacing=1,handletextpad=.25,handlelength=1,borderaxespad=0)

def comparison():
    s=data('ridge/scores').query("panel=='24Q4'").set_index(['scheme','method'])
    d=data('ridge/contrasts').query("panel=='24Q4'").set_index(['design_a','method_a','design_b','method_b'])
    cols=['delta','lo','hi']
    f,(a,b)=plt.subplots(1,2,figsize=(7.15,3.15),gridspec_kw={'width_ratios':[1.4,1]})
    f.subplots_adjust(wspace=.19,left=.21,right=.98)
    y=np.array([10,9,8,6.55,5.55,4.55,3.55,2.1,1.1,.1])
    for ax in (a,b):
        ax.set(yticks=y,yticklabels=LABELS if ax is a else [],ylim=(-.6,10.65))
        for pos in (7.27,2.82):
            ax.axhline(pos,color=LIGHT,lw=.8)
    for pos,m in zip(y,METHODS):
        comp,rand=[s.loc[(scheme,m),'r2'] for scheme in ('component','random')]
        a.hlines(pos,comp,rand,lw=1.7,color=GREY)
        a.plot(comp,pos,'o',color=BLUE,ms=5.5)
        a.plot(rand,pos,'D',color=GREEN,ms=4.3,mew=.45,mec='white')
        row=d.loc[('random',m,'component',m),cols]
        np.testing.assert_allclose(rand-comp,row.iloc[0])
        interval(b,row,pos,BLUE)
        b.text(.042,pos,f'{row.iloc[0]:+.3f}',va='center',fontsize=7.4)
    title(a,'A    Gene-mean prediction','Held-out '+r'$R^2$',False)
    title(b,'B    Paired change',r'Random − component  ($\Delta R^2$)')
    a.set_xlim(.035,.515)
    b.set_xlim(-.007,.054)
    b.set_xticks([0,.01,.02,.03,.04])
    key(a,[(BLUE,'o','Component'),(GREEN,'D','Random')],(.445,.817))
    save(f,'fig2_splits')

    f,(a,b)=plt.subplots(1,2,figsize=(7.18,2.88))
    f.subplots_adjust(wspace=.16,left=.205,right=.98)
    alpha=data('ridge/alpha').query("scheme=='component'")
    pos=np.arange(8)[::-1]
    for ax in (a,b):
        ax.set(yticks=pos,yticklabels=LABELS[:8] if ax is a else [],ylim=(-1.45,7.55))
    for i,m in zip(pos,METHODS[:8]):
        v=alpha[alpha.method==m]
        assert len(v)==15
        a.scatter(v.alpha,i+np.linspace(-.23,.23,len(v)),s=10,c=BLUE,alpha=.7,lw=0)
        a.plot(v.old.median(),i,marker='D',ms=4.4,color=INK)
        interval(b,d.loc[('component',m,'component',m+'_old'),cols],i,GREEN)
    a.set_xscale('log')
    a.axvline(100,lw=.9,ls='--',color=INK)
    a.set_xticks([.1,1,10,100,1000,10000],['0.1','1','10','100','1k','10k'])
    a.minorticks_off()
    title(a,'A    Validation choices','Ridge penalty  (log scale)',False)
    title(b,'B    Effect of extending the grid',r'Expanded − original  ($\Delta R^2$)')
    b.set_xticks([0,.02,.04,.06,.08])
    key(a,[(INK,'D','Old median'),(BLUE,'o','New fits')],(.005,.015))
    save(f,'fig3_heads')

def transfer():
    t=data('decision/results/transfer').query("universe=='intersection'").set_index(['panel','head','term'])
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.12))
    f.subplots_adjust(left=.19,right=.99,wspace=.20)
    for y,h in zip([3,2,1,-.3],['MLP','kNN','Ridge+','Observed24']):
        for p,dy,col,m in zip(PANEL[1:],[.14,-.14],[BLUE,GREEN],['o','D']):
            for ax,term in [(a,'later'),(b,'change')]:
                if term=='change' and h=='Observed24':
                    continue
                interval(ax,t.loc[(p,h,term),['estimate','ci_low','ci_high']],y+dy,col,m)
        if h!='Observed24':
            a.plot(t.loc[(PANEL[1],h,'24Q4'),'estimate'],y,'|',ms=12,mew=1.4,color=INK)
    a.set(yticks=[3,2,1,-.3],yticklabels=['Neural','Neighbours','Ridge','Measured 24Q4'],xlim=(.3,1))
    a.axhline(.35,lw=.75,color=LIGHT)
    b.set(yticks=[],xlim=(-.032,.002),xticks=[-.03,-.02,-.01,0])
    for ax in (a,b):
        ax.set_ylim(-.82,3.63)
    title(a,'B    Later scores on shared genes',r'$R^2$ on 17,067 genes',False)
    title(b,'C    Change from development',r'26Q3 − 24Q4  ($\Delta R^2$)')
    key(b,[(BLUE,'o','258 models'),(GREEN,'D','183 models')],(.015,.05))
    save(f,'fig4_transfer')

def group():
    d=data('decision/results/decomposition').query("panel=='24Q4'").set_index(['contrast','term'])
    p=data('decision/results/precision').set_index(['panel','group','percent','contrast'])
    cols=['estimate','ci_low','ci_high']
    f,((a,b),(c,e))=plt.subplots(2,2,figsize=(7.16,4.48))
    f.subplots_adjust(left=.135,right=.99,hspace=.66,wspace=.39)
    for i,h in enumerate(['kNN','Ridge+','Ridge','MLP']):
        v,w,total=[d.loc[(h,k),'estimate'] for k in ['between','within','pooled']]
        np.testing.assert_allclose(v+w,total)
        a.barh(i,v,color=GREEN,height=.48)
        a.barh(i,w,color=BLUE,height=.48)
        a.plot(total,i,'D',color='white',mec=INK,ms=4)
        a.text(.55,i,f'{total:.3f}',va='center',size=7)
        if h!='MLP':
            for term,y,col,m in [('between',i+.14,GREEN,'o'),('within',i-.14,BLUE,'s')]:
                interval(b,d.loc[('MLP - '+h,term),cols],y,col,m)
    a.set(yticks=range(4),yticklabels=['Neighbours','Ridge','Old ridge','Neural'],xlim=(-.17,.67))
    b.set(yticks=range(3),yticklabels=['Neighbours','Ridge','Old ridge'],ylim=(-.52,3.1))
    title(a,'A    Components of the pooled score',r'Contribution to $R^2$')
    title(b,'B    Where does the gain arise?',r'Neural − comparator  ($\Delta R^2$)')
    key(b,[(GREEN,'o','Between groups'),(BLUE,'s','Within groups')],(.01,.79))
    for ax,g,label in ((c,'common essential','C    Common essentials'),(e,'unlisted','D    Unlisted genes')):
        for i,pct in enumerate((10,5,1)):
            for j,panel in enumerate(PANEL):
                interval(ax,p.loc[(panel,g,pct,'MLP - Ridge+'),cols],i+.21*(1-j),
                         [INK,BLUE,GREEN][j],['s','o','D'][j],100)
        ax.set(yticks=range(3),yticklabels=['Top 10%','Top 5%','Top 1%'],ylim=(-.52,3.1))
        title(ax,label,'Neural − ridge recovery (percentage points)')
        key(ax,[(INK,'s','24Q4'),(BLUE,'o','258'),(GREEN,'D','183')],(.02,.81))
    save(f,'fig5_status')

def residual():
    d=data('crossed/results/metrics').set_index(['case','encoder','metric'])
    cols=['estimate','low','high']
    f,((a,b),(c,e))=plt.subplots(2,2,figsize=(7.16,4.76))
    f.subplots_adjust(left=.15,right=.985,hspace=.69,wspace=.42)
    for i,case in enumerate(['pure','C','B','A','seen']):
        for enc,col,m,dy in [('prot',GREEN,'o',.15),('esm',BLUE,'s',-.15)]:
            for ax,metric,scale in [(a,'r2',1000),(b,'r',1)]:
                interval(ax,d.loc[(case,enc,metric),cols],i+dy,col,m,scale)
    for ax in (a,b):
        ax.set(yticks=range(5),yticklabels=['Residual A','Joint C','Joint B','Joint A','Cells seen'] if ax is a else [],
               ylim=(-.53,5.34))
        ax.axhspan(.53,3.47,color='#EFF5F8',zorder=-2)
    title(a,'A    Loss and cell exposure',r'Residual $R^2$  (× 1,000)')
    title(b,'B    Within-gene association','Mean Pearson correlation')
    b.axvline(.05,color=GREY,ls='--',lw=.8)
    b.set_xlim(0,.052)
    key(a,[(GREEN,'o','ProtT5'),(BLUE,'s','ESM-2 650M')],(.02,.82))
    for case,col,m,dy,label in [('A',BLUE,'s',-.13,'Joint A'),('pure',GREEN,'o',.13,'Residual A')]:
        for q in range(1,6):
            interval(c,d.loc[(case,'prot',f'other_q{q}'),cols],q+dy,col,m,1000)
        for i,control in enumerate(['lineage','shuffle','random']):
            interval(e,d.loc[(case,'prot',f'vs_{control}_5'),cols],i+dy,col,m,100)
    c.set(yticks=range(1,6),yticklabels=['1  Low','2','3','4','5  High'],ylim=(.48,6.4))
    e.set(yticks=range(3),yticklabels=['Lineage mean','Shuffled','Random'],ylim=(-.52,3.08))
    title(c,'C    ProtT5 by variability quintile',r'Residual $R^2$  (× 1,000)')
    title(e,'D    ProtT5 cell recovery at 5%','Gain over control (percentage points)')
    for ax in (c,e):
        key(ax,[(BLUE,'s','Joint A'),(GREEN,'o','Residual A')],(.02,.82))
    save(f,'fig6_residual')

if __name__=='__main__':
    comparison()
    transfer()
    group()
    residual()
