"""Figure 4 (dataset preparation) redrawn at the printed width (2026-11-25), from draw_diagrams.py workflow()."""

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

def workflow():
    # 2026-12-17: step 2 now shows the stratified sample (candidates plus near and random strata), "slide" is written
    # "slope failures" as in the text, and the segment count is written 2750 as in the text and Table 2.
    fig,ax=canvas(6.4,2.95)
    findfont(FontProperties(family='Arial'),fallback_to_default=False)
    w=.21;g=(1-2*.015-4*w)/3;xs=[.015+i*(w+g) for i in range(4)]
    for x,title in zip(xs,['OSM roads','GSI slope failures','GSI orthophotos','DEM deposits']):
        box(ax,x,.825,w,.120,title,edge=BLUE,fill='#edf4f9',fs=LABEL)
    specs=[('1  Segment roads','50 m pieces'),
           ('2  Sample segments','Within 5 m of a\nslope failure\n+ near and random'),
           ('3  Verify visually','Blind review\n+ recheck'),
           ('4  Final dataset','2750 segments\n671 blocked')]
    y0,h=.225,.345
    for x,(title,sub) in zip(xs,specs):
        box(ax,x,y0,w,h,'',edge=TEAL,fill='#ecf8f5')
        ax.text(x+w/2,y0+h-.062,title,ha='center',va='center',fontsize=LABEL,color=INK)
        ax.text(x+w/2,y0+h/2-.040,sub,ha='center',va='center',fontsize=LABEL,color=INK,linespacing=1.25)
    for a,b in zip(xs[:-1],xs[1:]):arrow(ax,[(a+w+.008,y0+h/2),(b-.008,y0+h/2)])
    for x in xs[:3]:arrow(ax,[(x+w/2,.819),(x+w/2,y0+h+.006)],color=BLUE)
    cx=xs[3]+w/2;tx=xs[2]+w*.82
    arrow(ax,[(cx,.819),(cx,.690),(tx,.690),(tx,y0+h+.007)],color='#7863a8')
    ax.text((cx+tx)/2,.722,'Recheck selection',ha='center',fontsize=8.6,color='#7863a8')
    ax.text(.50,.095,'Road-centred patches  |  Verified labels  |  Masks  |  Spatial folds',ha='center',fontsize=LABEL,color=INK)
    save(fig,'Fig4')

if __name__ == '__main__':
    workflow(); print('saved Fig4')
