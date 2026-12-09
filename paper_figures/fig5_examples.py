"""Figure 5 (dataset examples) redrawn at the printed size (advisor figure-font comment, 2026-11-25).

Same five verified samples and the same segment outline as repo/road_v2/paper_figures.py fig_examples, transposed so
that each column is one segment and each row one acquisition; 6.3 in wide, text 8.5 pt or larger.
Needs the chips (road_v2/download_chips.py --ids ... --kinds pre post post_apr) and the road masks (scripts/unpack_masks.py).
"""
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DS = HERE.parent / 'road_v2' / 'dataset_noto2024_v0'
FIGS = HERE / 'out'; FIGS.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9})
SAMPLES = [('noto_00794', 'Blocked'), ('noto_00028', 'Blocked'), ('noto_00999', 'Blocked'),
           ('noto_00796', 'Clear'), ('noto_02759', 'Clear')]
KINDS = (('pre', 'Pre-event', 'pre_date'), ('post', 'Post-event', 'post_date'), ('post_apr', 'Later', 'post_apr_date'))
MONTH = {'01': 'Jan', '04': 'Apr'}
rows = {r['sample_id']: r for r in csv.DictReader(open(DS / 'samples.csv', encoding='utf-8-sig'))}
labels = {r['sample_id']: int(r['label']) for r in csv.DictReader(open(DS / 'labels_verified.csv', encoding='utf-8-sig'))}
assert all(labels[s] == (1 if lab == 'Blocked' else 0) for s, lab in SAMPLES)


def outline(sid):                                     # same as paper_figures.outline
    m = Image.open(DS / 'masks/road' / f'{sid}.png')
    corridor = np.array(m.filter(ImageFilter.MaxFilter(15))) > 0
    inner = np.array(Image.fromarray(corridor.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(5))) > 0
    return corridor & ~inner


def date(s):
    if len(s) == 4:
        return s
    parts = s.split('-')
    return (f'{int(parts[2])} ' if len(parts) == 3 else '') + f'{MONTH.get(parts[1], parts[1])} {parts[0]}'


fig, axes = plt.subplots(3, 5, figsize=(6.3, 4.55))
fig.subplots_adjust(left=.055, right=.995, top=.885, bottom=.01, wspace=.06, hspace=.2)
for j, (sid, lab) in enumerate(SAMPLES):
    r, e = rows[sid], outline(sid)
    axes[0, j].text(.5, 1.2, f'({chr(97 + j)}) {lab}\n{r["highway"]}', transform=axes[0, j].transAxes,
                    ha='center', va='bottom', fontsize=9, fontweight='bold' if lab == 'Blocked' else 'normal')
    for i, (kind, name, key) in enumerate(KINDS):
        a = axes[i, j]
        rgb = np.array(Image.open(DS / 'chips' / kind / f'{sid}.jpg').convert('RGB'))
        rgb[e] = (255, 43, 214)
        a.imshow(rgb); a.set_xticks([]); a.set_yticks([])
        a.set_title(date(r[key]), fontsize=8.5, pad=2)
        for s in a.spines.values():
            s.set_linewidth(.4)
        if j == 0:
            a.set_ylabel(name, fontsize=9)
fig.savefig(FIGS / 'Fig5.pdf', dpi=300)
fig.savefig(FIGS / 'Fig5.jpg', dpi=300, pil_kwargs={'quality': 92})
print('saved Fig5')
