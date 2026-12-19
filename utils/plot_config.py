from pathlib import Path
import matplotlib

# =============================================================================
# TEXT AND SAVING
# =============================================================================
TEX = {"text.usetex": True, "font.family": "Helvetica"}
SIZES = {
    "axes.titlesize": 15,
    "axes.labelsize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
}
SAVE = {"dpi": 300, "bbox_inches": "tight", "pad_inches": 0.2}


# =============================================================================
# COLORS
# =============================================================================
# P and S arrivals
PHASE_COLORS = {"P": "#2C6A96", "S": "#E69F00"}

# Test sets: pastel tints of the xcolor hues used in the paper's TikZ figures, a bit
# stronger than their fills (10-20 %) so that stacked bars stay distinguishable
SET_COLORS = {
    "STEAD": "#A6A6FF",         # blue!35
    "CEED": "#FFD2A6",          # orange!35
    "CREW": "#6EC28E",          # green!30
    "ETHZ": "#E9A6BC",          # purple!35
    "INSTANCE": "#A6FFFF",      # cyan!35
}
EDGE = "#4D4D4D"                # black!70

# Run name (without tag and seed) -> label, colour, line style
MAIN = {
    "arru":          ("ARRU", "#882255", "--"),
    "epick":         ("EPick", "#44AA99", ":"),
    "eqtransformer": ("EQTransformer", "#E69F00", "-"),
    "gpd":           ("GPD", "#D55E00", "-."),
    "phasenet":      ("PhaseNet", "#009E73", "-"),
    "16_full":       ("FUFNO 16", "#0072B2", "-"),
    "12_full":       ("FUFNO 12", "#56B4E9", "--"),
    "6_full":        ("FUFNO 6", "#CC79A7", ":"),
    "12_fufno_0":    ("FUFNO 0", "#999999", "-."),
}
ABLATIONS = {
    "12_full":             ("FUFNO 12", "#56B4E9", "-"),
    "12_spec_off":         ("Spec-off", "#E69F00", "-"),
    "12_spec_off_matched": ("Spec-off matched", "#D55E00", "--"),
    "12_fufno_0":          ("FUFNO 0", "#999999", "-."),
    "12_gate_off":         ("Gate-off", "#009E73", ":"),
    "12_cutoff_low":       (r"$f_{\max}$ = 0.25 Hz", "#CC79A7", "-"),
    "12_cutoff_nyquist":   ("Full band", "#0072B2", ":"),
    "12_aux_head":         ("Aux head", "#882255", "--"),
    "12_original":         ("Original layer", "#000000", "-"),
}
# Colours of runs that are in neither table
FALLBACK = ["#000000", "#F0E442", "#117733", "#AA4499"]

# Spectral blocks of the gate figures
BLOCK_COLORS = {"enc2.block": "#0072B2", "enc3.block": "#E69F00", "bottleneck": "#009E73"}


# =============================================================================
# FUNCTIONS
# =============================================================================
def use_tex():
    """
    Sets LaTeX text with the Helvetica font.
    """
    matplotlib.rcParams.update(TEX)


def use_sizes():
    """
    Sets the title, label and tick font sizes of SIZES.
    """
    matplotlib.rcParams.update(SIZES)


def save(fig, path):
    """
    Saves a figure with the SAVE settings, creating its folder, and closes it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    path : str or pathlib.Path
        Output file; the extension sets the format.
    """
    import matplotlib.pyplot as plt
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, **SAVE)
    plt.close(fig)
    print(f"wrote {path}")
