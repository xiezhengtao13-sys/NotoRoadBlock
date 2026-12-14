"""Figure 2 (network architecture) redrawn at the printed width (advisor figure-font comment, 2026-11-25).
Copied from repo/road_v2/paper_revision/draw_diagrams.py network(); canvas 6.2 in wide, text 8.3 pt or larger."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.transforms import Bbox
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'road_v2'))
from paper_plot_style import apply_fonts, TITLE, LABEL, SMALL

OUT = Path(__file__).resolve().parent / "out"
DS = Path(__file__).resolve().parent.parent / "road_v2" / "dataset_noto2024_v0"
apply_fonts()
INK, BLUE, TEAL, AMBER = "#142b3b", "#326d9a", "#278b80", "#c68937"

def box(ax,x,y,w,h,text,edge=BLUE,fill="#edf4f9",fs=LABEL):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.006,rounding_size=0.012",fc=fill,ec=edge,lw=.85))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fs,color=INK,linespacing=1.4)

def arrow(ax, pts, color=INK):
    if len(pts)>2: ax.plot(*np.array(pts[:-1]).T,color=color,lw=.9,clip_on=False)
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle="-|>",mutation_scale=9,lw=.9,color=color,shrinkA=0,shrinkB=1,clip_on=False))

def canvas(w,h):
    fig=plt.figure(figsize=(w,h));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');return fig,ax

def save(fig,name):
    OUT.mkdir(parents=True,exist_ok=True)
    # The full-canvas axes enlarge bbox_inches='tight' with empty margins. Crop
    # to the actual diagram artists, including the inset orthophotos and wires.
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    bounds=[]
    for ax in fig.axes:
        for artist in [*ax.texts,*ax.patches,*ax.lines,*ax.images]:
            if artist.get_visible():
                bounds.append(artist.get_window_extent(renderer))
    content=Bbox.union(bounds).transformed(fig.dpi_scale_trans.inverted())
    crop=Bbox.from_extents(content.x0-.035,content.y0-.035,
                           content.x1+.035,content.y1+.035)
    for ext in ('png','pdf','svg'): fig.savefig(OUT/f'{name}.{ext}',dpi=400,facecolor='white',bbox_inches=crop)
    plt.close(fig)

def network():
    # 2026-12-14: labels moved clear of the box edges, wider boxes for the longer labels,
    # and the symbols set as in the text (F3, F4, f^pre, f^post).
    fig,ax=canvas(6.2,3.45)
    # One shared encoder with named F4/F3 outputs avoids duplicate long return wires.
    for kind,y,lab in [('pre',.76,'Pre-event'),('post',.53,'Post-event')]:
        a=fig.add_axes([.015,y-.072,.094,.144]);a.imshow(Image.open(DS/f'chips/{kind}/noto_00794.jpg'));a.axis('off')
        ax.text(.062,y+.094,lab,ha='center',fontsize=LABEL)
        arrow(ax,[(.111,y),(.148,y)])
    box(ax,.155,.330,.155,.517,'Shared\nConvNeXt-T\nencoder',fs=9.2)
    box(ax,.362,.660,.278,.187,'Global features\nGAP + LN\n'
        r'$\mathbf{f}^{pre}$, $\mathbf{f}^{post}$, $|\mathbf{f}^{post}-\mathbf{f}^{pre}|$',fs=8.6)
    arrow(ax,[(.316,.758),(.356,.758)])
    ax.text(.336,.790,r'$\mathbf{F}_4$',ha='center',va='bottom',fontsize=8.6,color=BLUE)
    box(ax,.362,.330,.130,.137,'Shared\nprojection',fill='white',fs=8.8)
    box(ax,.520,.330,.125,.137,'Local\nmatching',edge='#7863a8',fill='#f6f2fb',fs=8.8)
    box(ax,.675,.330,.160,.137,'Road + global\npooling',edge=TEAL,fill='#ecf8f5',fs=8.8)
    arrow(ax,[(.316,.399),(.356,.399)])
    ax.text(.336,.431,r'$\mathbf{F}_3$',ha='center',va='bottom',fontsize=8.6,color=BLUE)
    arrow(ax,[(.498,.399),(.514,.399)])
    arrow(ax,[(.651,.399),(.669,.399)])
    ax.text(.427,.305,'1 × 1 conv,\nL2 norm',ha='center',va='top',fontsize=8.3,color='#526575',linespacing=1.25)
    ax.text(.5825,.305,'3 × 3\nsoft alignment',ha='center',va='top',fontsize=8.3,color='#526575',linespacing=1.25)
    box(ax,.675,.160,.160,.100,'Road mask',edge=TEAL,fill='white',fs=8.8)
    arrow(ax,[(.755,.266),(.755,.324)],color=TEAL)
    box(ax,.675,.560,.160,.115,'Concatenate',edge=AMBER,fill='#fff8ed',fs=8.8)
    arrow(ax,[(.646,.706),(.660,.706),(.660,.618),(.669,.618)])
    arrow(ax,[(.755,.473),(.755,.554)],color=TEAL)
    # Put the post head above the fused head so the global and local wires do not cross.
    box(ax,.863,.710,.125,.097,'Post head',edge=TEAL,fill='#ecf8f5',fs=8.6)
    ax.text(.751,.772,r'$\mathbf{f}^{post}$',ha='center',va='bottom',fontsize=8.6,color=BLUE)
    arrow(ax,[(.646,.758),(.857,.758)])
    box(ax,.863,.570,.125,.097,'Fused head',edge=TEAL,fill='#ecf8f5',fs=8.6)
    arrow(ax,[(.841,.618),(.857,.618)])
    box(ax,.863,.160,.125,.140,'Mean of\nsigmoids',edge=INK,fill='white',fs=8.6)
    arrow(ax,[(.994,.758),(1.035,.758),(1.035,.230),(.994,.230)])
    arrow(ax,[(.9255,.564),(.9255,.306)])
    ax.text(.9255,.135,'p(blocked)',ha='center',va='top',fontsize=8.8,color=INK)
    ax.text(.501,.868,'GLOBAL BRANCH',ha='center',va='bottom',fontsize=TITLE,fontweight='bold',color=BLUE)
    ax.text(.5985,.488,'LOCAL CHANGE BRANCH',ha='center',va='bottom',fontsize=TITLE,fontweight='bold',color=TEAL)
    save(fig,'Fig2')


if __name__ == '__main__':
    network(); print('saved Fig2')
