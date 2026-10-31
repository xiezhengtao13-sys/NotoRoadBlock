"""Shared Arial typography for manuscript figures, including mathematical ticks."""
import matplotlib as mpl
from matplotlib.font_manager import FontProperties, findfont

TITLE = 10
LABEL = 9
SMALL = 8


def apply_fonts():
    # Fail clearly rather than silently substituting another typeface.
    for family in ("Arial", "Arial:bold", "Arial:italic"):
        findfont(FontProperties(family) if ":" in family else FontProperties(family=family),
                 fallback_to_default=False)
    settings = {
        "font.family": "Arial", "font.sans-serif": ["Arial"], "font.size": LABEL,
        "axes.titlesize": TITLE, "axes.titleweight": "bold", "axes.labelsize": LABEL,
        "xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "legend.fontsize": SMALL,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.tt": "Arial",
        "mathtext.cal": "Arial:italic", "mathtext.fallback": None,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    }
    if "mathtext.bfit" in mpl.rcParams:
        settings["mathtext.bfit"] = "Arial:bold:italic"
    mpl.rcParams.update(settings)
