"""Plots for the allocation comparison and the shared Gateway mission (Figs. 5 and 6)."""

import csv

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D


def _read(source):
    with source.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


PALETTE = ["#1767A4", "#CE6916", "#127D68", "#794DA9"]
MARKS = ["o", "s", "^", "D"]
AGENT = ["#E37915", "#109DB4", "#A455CE"]
INK = "#18232E"
GRID = "#DCE3E9"
STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9.2,
    "axes.labelsize": 10,
    "axes.linewidth": 0.65,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.major.pad": 2.2,
    "ytick.major.pad": 2.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.48,
    "axes.axisbelow": True,
    "svg.fonttype": "none",
    "svg.hashsalt": "gateway-study",
    "pdf.fonttype": 42,
    "pdf.compression": 9,
    "savefig.facecolor": "white",
    "path.simplify": False,
    "axes.grid": False,
    "legend.frameon": False,
}


def _figure(w, h):
    return plt.figure(figsize=(w / 72, h / 72), dpi=144)


def _axes(fig, x, y, w, h):
    a, b = fig.get_size_inches() * 72.0
    return fig.add_axes([x / a, y / b, w / a, h / b])


def _caption(fig, x, y, s, **props):
    a, b = fig.get_size_inches() * 72.0
    return fig.text(x / a, y / b, s, ha="center", va="center", **props)


def _legend(fig, items, y, ncols, space=2.0, size=9.5):
    fig.legend(
        handles=items,
        loc="center",
        bbox_to_anchor=(0.5, y / (fig.get_figheight() * 72)),
        frameon=False,
        ncol=ncols,
        handlelength=1.9,
        handletextpad=0.55,
        columnspacing=space,
        borderaxespad=0,
        borderpad=0,
        fontsize=size,
    )


def _save(fig, output, title):
    fig.savefig(output, metadata={"Title": title, "CreationDate": None, "ModDate": None})
    plt.close(fig)


@mpl.rc_context(STYLE)
def plot_progress(report, output):
    """Mean time by observation rank and paired differences relative to GNN."""
    fig = _figure(466, 187)
    a = _axes(fig, 31, 45, 190, 115)
    b = _axes(fig, 268, 45, 192, 115)
    handles = []

    for ix, (method, times) in enumerate(report["acceptance_s"].items()):
        x = np.arange(1, len(times) + 1)
        color = PALETTE[ix]
        props = dict(
            marker=MARKS[ix], ms=3.4, mew=0.82, mfc="white", color=color, lw=1.12, label=method
        )
        (line,) = a.plot(x, times, **props)
        handles.append(line)
        if method != "GNN":
            gap = report["gnn_savings_s"][method]
            b.fill_between(x, *gap["ci95"], alpha=0.135, lw=0, color=color)
            b.plot(x, gap["mean"], **props)
    _legend(fig, handles, 179, 4, 2.25, 9.8)
    a.set_ylim(0, 240)
    a.set_yticks([0, 50, 100, 150, 200])
    a.set_ylabel("Elapsed time (s)", labelpad=2.5)
    b.set_ylim(-5, 63)
    b.set_yticks([0, 10, 20, 30, 40, 50, 60])
    b.set_ylabel("Time difference (s)", labelpad=2.5)
    b.axhline(0, c="#788592", lw=0.7, ls=(0, (3, 2)), zorder=1)
    for ax in (a, b):
        ax.set(xlim=(0.72, 8.28), xticks=x)
        ax.set_xlabel("Number of completed observations", labelpad=2.0)
        ax.grid(axis="y")
    _caption(fig, 124, 8, "a) Mean time to each observation", fontsize=10)
    _caption(fig, 364, 8, "b) Baseline time minus GNN time", fontsize=10)

    _save(fig, output, "Gateway inspection — observation times")


@mpl.rc_context(STYLE)
def plot_assignment(data, output):
    """Trajectories, assignments, releases and observation times for one mission."""
    pos = _read(data / "positions.csv")
    assignments = _read(data / "assignments.csv")
    events = _read(data / "events.csv")
    targets = _read(data / "targets.csv")
    fig = _figure(466, 464)

    def marker(s, t, size, fc="white", c=INK):
        return Line2D([], [], ls="none", marker=s, ms=size, mfc=fc, mec=c, mew=0.8, label=t)

    _legend(
        fig,
        [Line2D([], [], lw=1.35, color=c, label=rf"$i_{k + 1}$") for k, c in enumerate(AGENT)]
        + [marker("o", "Start", 4.1, INK), marker("s", "End", 4.25), marker("D", "Viewpoint", 3.6)],
        456,
        6,
        1.65,
        9.6,
    )
    _legend(
        fig,
        [
            marker("v", "Assigned target observed", 4.2, INK),
            marker("o", "Other target observed", 4.0),
            marker("x", "Unfinished task released", 4.3),
        ],
        442,
        3,
        1.2,
        9.3,
    )
    for j, m in enumerate(dict.fromkeys(row["method"] for row in events)):
        left = 35 + 232 * (j % 2)
        low = 222 - 216 * (j // 2)
        p = _axes(fig, left, low + 96, 192, 108)
        a = _axes(fig, left, low + 34, 192, 36)
        p.set_xlim(-27, 69)
        p.set_ylim(-38, 16)
        p.set_aspect("equal", adjustable="box")
        p.set_xticks([-20, 0, 20, 40, 60])
        p.set_yticks([-30, -15, 0, 15])
        p.grid(True)
        p.set_ylabel("$z$ (m)", labelpad=2)
        p.set_xlabel("$x$ (m)", labelpad=0.6)
        a.set_xlim(0, 350)
        a.set_ylim(0.38, 3.62)
        a.set_xticks([0, 50, 100, 150, 200, 250, 300, 350])
        a.set_yticks([1, 2, 3], ["$i_3$", "$i_2$", "$i_1$"])
        a.tick_params(axis="y", length=0, pad=4)
        a.spines["left"].set_visible(False)
        a.grid(axis="x")
        a.set_xlabel("Time (s)", labelpad=1)
        for i, c in enumerate(AGENT):

            def belongs(r):
                return r["method"] == m and int(r["inspector"]) == i + 1

            path = np.array([[float(r["x_m"]), float(r["z_m"])] for r in pos if belongs(r)])
            p.plot(*path.T, c=c, lw=1.06, solid_capstyle="round")
            p.plot(*path[0], "o", mfc=c, mec="white", mew=0.55, ms=4.4, zorder=6)
            p.plot(*path[-1], "s", mfc="white", mec=c, mew=0.95, ms=5.2, zorder=5)
            face = 0.76 + 0.24 * np.asarray(to_rgb(c))
            for r in filter(belongs, assignments):
                t0, t1 = float(r["start_s"]), float(r["end_s"])
                y = 3 - i
                a.barh(y, t1 - t0, left=t0, height=0.83, fc=face, ec=c, linewidth=0.56)
                a.text(
                    (t0 + t1) / 2,
                    y,
                    rf"$j_{{{r['j']}}}$",
                    ha="center",
                    va="center",
                    fontsize=7.3 if t1 - t0 < 20 else 8.3,
                )
                if r["reason"] == "released":
                    a.plot(t1, y - 0.35, "x", ms=4.5, mew=1.05, c=INK, zorder=6, clip_on=False)
        for r in events:
            if r["method"] != m:
                continue
            idx = int(r["observer"]) - 1
            assigned = int(r["same_assignment"])
            a.plot(
                float(r["time_s"]),
                3 - idx + (-0.395 if assigned else 0.39),
                "v" if assigned else "o",
                ms=3.95,
                mfc=INK if assigned else "white",
                mec=INK,
                mew=0.75,
                zorder=7,
                clip_on=False,
            )
        offsets = {
            2: (-5, -11),
            3: (-6, 7),
            6: (7, 4),
            7: (7, -3),
            8: (-6, 4),
            10: (8, -2),
            13: (-5, 8),
            14: (-5, 6),
        }
        for t in targets:
            h = int(t["j"])
            xy = (float(t["x_m"]), float(t["z_m"]))
            p.plot(*xy, "D", ms=3.15, mec=INK, mfc="white", mew=0.61, zorder=5.5)
            if j == 0:
                p.annotate(
                    str(h),
                    xy,
                    xytext=offsets[h],
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    fontsize=8.4,
                    zorder=8,
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="white")],
                )

        finish = max(float(row["time_s"]) for row in events if row["method"] == m)
        label = "GNN (Ours)" if m == "GNN" else m
        _caption(fig, left + 96, low + 1, f"{'abcd'[j]}) {label}, {finish:.2f} s", fontsize=10.25)
    _save(fig, output, "Gateway inspection — trajectories and assignments")
