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

OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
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
    fig,ax=canvas(6.2,3.45)
    # One shared encoder with named F4/F3 outputs avoids duplicate long return wires.
    for kind,y,lab in [('pre',.76,'Pre-event'),('post',.53,'Post-event')]:
        a=fig.add_axes([.015,y-.072,.094,.144]);a.imshow(Image.open(DS/f'chips/{kind}/noto_00794.jpg'));a.axis('off')
        ax.text(.062,y+.094,lab,ha='center',fontsize=LABEL)
        arrow(ax,[(.111,y),(.148,y)])
    box(ax,.155,.330,.155,.517,'Shared\nConvNeXt-T\nencoder',fs=9.2)
    box(ax,.365,.660,.275,.187,'Global features\nGAP + LN\nfpre, fpost, |fpost - fpre|',fs=8.6)
    arrow(ax,[(.316,.758),(.359,.758)])
    ax.text(.337,.800,'F4',ha='center',fontsize=8.3,color=BLUE)
    box(ax,.365,.330,.135,.137,'Shared\nprojection',fill='white',fs=8.8)
    box(ax,.530,.330,.130,.137,'Local\nmatching',edge='#7863a8',fill='#f6f2fb',fs=8.8)
    box(ax,.690,.330,.140,.137,'Road + global\npooling',edge=TEAL,fill='#ecf8f5',fs=8.8)
    arrow(ax,[(.316,.399),(.359,.399)])
    ax.text(.337,.442,'F3',ha='center',fontsize=8.3,color=BLUE)
    arrow(ax,[(.506,.399),(.524,.399)])
    arrow(ax,[(.666,.399),(.684,.399)])
    ax.text(.420,.255,'1 x 1 conv,\nL2 norm',ha='center',fontsize=8.3,color='#526575')
    ax.text(.600,.255,'3 x 3\nsoft alignment',ha='center',fontsize=8.3,color='#526575')
    box(ax,.690,.160,.140,.100,'Road mask',edge=TEAL,fill='white',fs=8.8)
    arrow(ax,[(.760,.266),(.760,.324)],color=TEAL)
    box(ax,.690,.560,.140,.115,'Concatenate',edge=AMBER,fill='#fff8ed',fs=8.8)
    arrow(ax,[(.646,.706),(.665,.706),(.665,.618),(.684,.618)])
    arrow(ax,[(.760,.473),(.760,.554)],color=TEAL)
    # Put the post head above the fused head so the global and local wires do not cross.
    box(ax,.865,.710,.110,.097,'Post head',edge=TEAL,fill='#ecf8f5',fs=8.6)
    ax.text(.751,.794,'fpost',ha='center',va='center',fontsize=8.5,color=BLUE)
    arrow(ax,[(.646,.758),(.859,.758)])
    box(ax,.865,.570,.110,.097,'Fused head',edge=TEAL,fill='#ecf8f5',fs=8.6)
    arrow(ax,[(.836,.618),(.859,.618)])
    box(ax,.865,.160,.110,.140,'Mean of\nsigmoids',edge=INK,fill='white',fs=8.6)
    arrow(ax,[(.981,.758),(1.026,.758),(1.026,.230),(.981,.230)])
    arrow(ax,[(.920,.564),(.920,.306)])
    ax.text(.920,.120,'p(blocked)',ha='center',fontsize=8.8,color=INK)
    ax.text(.505,.868,'GLOBAL BRANCH',ha='center',va='bottom',fontsize=TITLE,fontweight='bold',color=BLUE)
    ax.text(.5975,.488,'LOCAL CHANGE BRANCH',ha='center',va='bottom',fontsize=TITLE,fontweight='bold',color=TEAL)
    save(fig,'Fig2')


if __name__ == '__main__':
    network(); print('saved Fig2')
