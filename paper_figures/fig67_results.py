"""Figure 6 (model comparison) redrawn at the printed width (2026-11-25).

2026-12-17: draws Figure 6 only (Figure 7 is drawn by fig7_loro.py), and names the conventional Siamese network as
in the text.

Runs road_v2/paper_results.py fig_models unchanged, except that the canvas is 6.3 in wide instead
of 7.2 in, so their 8-9 pt text is printed at 8-9 pt rather than scaled to 7 pt. Reads only saved results CSV/JSON.
"""
import shutil, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'road_v2'))
import paper_results as pr  # noqa: E402

TMP = HERE / 'out' / 'paper_results_tmp'
(TMP / 'figures').mkdir(parents=True, exist_ok=True)
(TMP / 'tables').mkdir(parents=True, exist_ok=True)
pr.PAPER = TMP
_subplots = plt.subplots
plt.subplots = lambda *a, **k: _subplots(*a, **{**k, 'figsize': (6.3, k['figsize'][1])} if 'figsize' in k else k)
_old_global = pr.GLOBAL
pr.GLOBAL = 'Conventional Siamese, global fusion, pre + post'
pr.FT = [(k, pr.GLOBAL if v == _old_global else v) for k, v in pr.FT]
src = 'verified'
rows, fz = pr.collect(src)
# fig_models: at 6.3 in the three-column legend no longer fits, so it is set in two columns with a taller canvas
import inspect
code = inspect.getsource(pr.fig_models)
for x, y in (("figsize=(7.2, 4.5)", "figsize=(6.3, 4.95)"), ("ncol=3", "ncol=2"),
             ("bbox_to_anchor=(0.55, 0.0)", "bbox_to_anchor=(0.5, 0.0)"), ("rect=(0, 0.1, 1, 1)", "rect=(0, 0.13, 1, 1)")):
    assert x in code, x
    code = code.replace(x, y)
exec(code, pr.__dict__)
outs = [pr.fig_models(rows, src)]
for o, name in zip(outs, ('Fig6',)):
    o = Path(o)
    pdf = o.with_suffix('.pdf')
    shutil.copy(pdf if pdf.exists() else o, HERE / 'out' / (name + (pdf.suffix if pdf.exists() else o.suffix)))
    print(name, '<-', pdf if pdf.exists() else o)
