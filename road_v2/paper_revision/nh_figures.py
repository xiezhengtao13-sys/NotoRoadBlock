"""Reproducible vector workflow and study-map exports for Natural Hazards."""
from pathlib import Path
import sys, csv, json, urllib.request, io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
from matplotlib.collections import LineCollection
from PIL import Image
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from paper_plot_style import apply_fonts
apply_fonts()
OUT=ROOT/'paper_revision/qa/natural_hazards/vector_figures'
OUT.mkdir(parents=True,exist_ok=True)
INK='#18384b'; BLUE='#326d9a'; TEAL='#278b80'

def workflow():
    fig,axs=plt.subplots(1,4,figsize=(7.2,3.0),gridspec_kw={'wspace':.13})
    titles=['(a) Road\nsegments','(b) Paired\ninputs','(c) Siamese\nnetwork','(d) Inspection\nranking']
    for ax,title in zip(axs,titles):
        ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
        ax.text(.5,.98,title,ha='center',va='top',fontsize=8.5,fontweight='bold',color=INK)
    ax=axs[0]
    ax.add_patch(Rectangle((.03,.20),.94,.64,fc='#eef3e8',ec='#d3ddd0',lw=.7))
    for pts in [[(.08,.73),(.27,.39),(.55,.51),(.89,.27)],[(.22,.22),(.39,.50),(.65,.70),(.91,.77)]]:
        ax.plot(*np.array(pts).T,lw=8,color='white',solid_capstyle='round')
        ax.plot(*np.array(pts).T,lw=1.6,color='#6f7e81')
    pts=np.array([[.08,.73],[.15,.61],[.21,.50],[.27,.39],[.40,.45],[.55,.51],[.69,.41],[.89,.27]])
    ax.scatter(*pts.T,s=15,facecolor=BLUE,edgecolor='white',linewidth=.5,zorder=4)
    ax.text(.5,.09,'Divide mapped roads\ninto 50 m segments',ha='center',va='center',fontsize=8,color=INK)
    ax=axs[1]
    for phase,x,label in [('pre',.02,'Pre-event'),('post',.52,'Post-event')]:
        a=ax.inset_axes([x,.46,.46,.34]); a.imshow(Image.open(ROOT/f'dataset_noto2024_v0/chips/{phase}/noto_00794.jpg'));a.axis('off')
        ax.text(x+.23,.84,label,ha='center',fontsize=7.5,color=INK)
    a=ax.inset_axes([.31,.19,.38,.23]);a.imshow(Image.open(ROOT/'dataset_noto2024_v0/masks/road/noto_00794.png'),cmap='gray',vmin=0,vmax=255);a.axis('off')
    ax.text(.5,.10,'Road-centred patches\nand a target-road mask',ha='center',va='center',fontsize=8,color=INK)
    ax=axs[2]
    def box(x,y,w,h,text,fc):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008,rounding_size=.015',fc=fc,ec=BLUE,lw=.7))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=7.5,color=INK)
    def arr(a,b): ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,lw=.8,color=INK))
    box(.10,.68,.80,.16,'Shared image\nencoder','#edf4f9')
    box(.03,.38,.44,.19,'Global\nfeatures','#edf4f9')
    box(.54,.38,.44,.19,'Local road\nchange','#ecf8f5')
    arr((.35,.68),(.25,.58));arr((.65,.68),(.76,.58))
    box(.10,.12,.80,.18,'Blockage\nprobability','#fff4e4')
    arr((.25,.38),(.38,.30));arr((.76,.38),(.63,.30))
    ax=axs[3]
    pts=np.array([[.1,.76],[.29,.66],[.43,.49],[.59,.39],[.80,.29],[.93,.22]])
    segs=np.stack([pts[:-1],pts[1:]],axis=1)
    colors=['#f6c76a','#e68847','#bb352f','#df6840','#f2b55f']
    ax.add_collection(LineCollection(segs,colors=colors,linewidths=6,zorder=2))
    ax.scatter(*pts.T,s=15,color='white',edgecolor='#7f8c8d',linewidth=.6,zorder=3)
    ax.annotate('Inspect first',xy=(.51,.44),xytext=(.57,.72),fontsize=7.5,ha='center',color=INK,arrowprops={'arrowstyle':'->','lw':.8,'color':INK})
    ax.text(.5,.10,'Rank segments for\nfollow-up inspection',ha='center',va='center',fontsize=8,color=INK)
    for i in range(3):
        x=(axs[i].get_position().x1+axs[i+1].get_position().x0)/2
        fig.add_artist(FancyArrowPatch((x-.010,.51),(x+.010,.51),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=8,lw=.8,color=INK))
    fig.savefig(OUT/'Fig1.pdf',bbox_inches='tight',pad_inches=.04)
    fig.savefig(OUT/'Fig1.png',dpi=600,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)

def study_map():
    import paper_figures as pf
    cache=OUT/'map_tiles';cache.mkdir(exist_ok=True)
    def tile(layer,z,x,y,ext='png'):
        f=cache/f'{layer}_{z}_{x}_{y}.{ext}'
        if f.with_suffix('.absent').exists(): return None
        if not f.exists():
            u=f'https://cyberjapandata.gsi.go.jp/xyz/{layer}/{z}/{x}/{y}.{ext}'
            try:
                with urllib.request.urlopen(u,timeout=20) as r: f.write_bytes(r.read())
            except urllib.error.HTTPError as e:
                if e.code==404:
                    f.with_suffix('.absent').write_text('HTTP 404: no GSI land tile at this coordinate')
                    return None
                raise
            except Exception as e:
                raise RuntimeError('Base-map source unavailable: '+u) from e
        return Image.open(f).convert('RGBA')
    pf.tile=tile;pf.OUT=OUT
    labels={r['sample_id']:int(r['label']) for r in csv.DictReader(open(pf.DS/'labels_verified.csv',encoding='utf8'))}
    rows=[dict(r,y=labels[r['sample_id']]) for r in csv.DictReader(open(pf.DS/'samples.csv',encoding='utf-8-sig')) if labels.get(r['sample_id'],-9)>=0]
    original=matplotlib.figure.Figure.savefig
    def save(self,path,*args,**kwargs):
        if str(path).endswith('fig1_study_area.png'):
            ax=self.axes[0]; h=ax.get_ylim()[0]
            for line in ax.lines:
                ys=np.asarray(line.get_ydata())
                if len(ys)==2 and np.all(ys==175): line.set_ydata([h*.65,h*.65])
            for txt in ax.texts:
                if txt.get_text()=='10 km': txt.set_y(h*.65-8)
            original(self,OUT/'Fig3.pdf',bbox_inches='tight',facecolor='white',dpi=600)
            original(self,OUT/'Fig3.png',bbox_inches='tight',facecolor='white',dpi=600)
        else: original(self,path,*args,**kwargs)
    matplotlib.figure.Figure.savefig=save
    try: pf.fig_study_area(rows)
    finally: matplotlib.figure.Figure.savefig=original

if __name__=='__main__':
    if '--map' in sys.argv: study_map()
    else: workflow()
