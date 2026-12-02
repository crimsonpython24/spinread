import matplotlib

BLUE, ORANGE, GRAY, DARK = "C0", "C1", "0.6", "black"
FONT = 7.0
TITLE = 8.0
DPI = 250
COLUMN_WIDTH = 3.25

RC = {
    "font.size": FONT,
    "axes.titlesize": TITLE,
    "axes.labelsize": FONT,
    "xtick.labelsize": FONT,
    "ytick.labelsize": FONT,
    "legend.fontsize": FONT,
    "legend.frameon": False,
    "savefig.dpi": DPI,
}


def apply():
    matplotlib.rcdefaults()
    matplotlib.rcParams.update(RC)


def finish(figure, path, **adjust):
    figure.subplots_adjust(**adjust)
    figure.savefig(path)
