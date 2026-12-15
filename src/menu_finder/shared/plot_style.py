"""The shared look of the plotly figures in the report, so every script draws them the same way.

Importing this module registers the "thesis" template and makes it plotly's default: no background,
a black left + bottom axis with outside ticks, and font size 15 (plotly's 12 is too small in the report;
titles, ticks, legends and bar labels all scale from it).

    MARGIN        the default figure margins
    plot_title()  a bold title with an optional small subtitle line
    save_plot()   write a figure to plots/

@author: Rakul Tórgarð & Claude Code
@review: Rakul Tórgarð

Usage:
    from menu_finder.shared.plot_style import MARGIN, plot_title, save_plot
"""
import plotly.graph_objects as go
import plotly.io as pio

from menu_finder.shared.config import PLOTS_DIR

MARGIN = {"r": 20, "t": 80, "l": 20, "b": 60}

thesis_template = go.layout.Template(pio.templates["plotly"])
thesis_template.layout.update(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="white", font=dict(size=15))
axis_style = dict(showline=True, linecolor="black", linewidth=1, ticks="outside", tickcolor="black", ticklen=5,
                  showgrid=False, zeroline=False, mirror=False)   # mirror=False: only left + bottom, no box
thesis_template.layout.xaxis.update(axis_style)
thesis_template.layout.yaxis.update(axis_style)
pio.templates["thesis"] = thesis_template
pio.templates.default = "thesis"


def plot_title(title, subtitle=None):
    """A bold title, with an optional small subtitle line (e.g. "n = 439 restaurants")."""
    return f"<b>{title}</b>" + (f"<br><sup>{subtitle}</sup>" if subtitle else "")


def save_plot(fig, filename):
    fig.write_image(PLOTS_DIR / filename)
    print(f"Saved {PLOTS_DIR / filename}")
