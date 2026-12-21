import functools
from collections import Counter
import os
import re
import math
import argparse
from utils import (
    process_results,
    read_experiment_results,
    format_task_for_title,
    task_group_mapping,
    aggregate_group_mapping,
    group_aliases,
    EURO_EVAL_FR_TASK_TYPES,
    EURO_EVAL_FR_NUM_RUNS,
    training_tokens_are_estimated,
    TASK_CATEGORIES,
)
from agg_score import (
    CHANCE_CORRECTED_METRICS,
    calculate_agg_score,
    get_info,
    check_benchmarks_by_tasktype,
    normalize_within_range,
)
from agg_score import random_baseline as chance_level
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# Global style configuration
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "lines.linewidth": 1.8,
        "lines.markersize": 5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Curated color palette (colorblind-friendly, high contrast)
_PALETTE = [
    "#4C72B0",  # blue
    "#DD8452",  # orange
    "#55A868",  # green
    "#C44E52",  # red
    "#8172B3",  # purple
    "#937860",  # brown
    "#DA8BC3",  # pink
    "#8C8C8C",  # grey
    "#CCB974",  # olive
    "#64B5CD",  # cyan
    "#1F77B4",  # dark blue
    "#FF7F0E",  # vivid orange
    "#2CA02C",  # vivid green
    "#D62728",  # vivid red
    "#9467BD",  # vivid purple
    "#8C564B",  # dark brown
    "#E377C2",  # vivid pink
    "#7F7F7F",  # medium grey
    "#BCBD22",  # yellow-green
    "#17BECF",  # teal
]


def resolve_group(g):
    """Resolve a group spec into a list of (task, metric) tuples.

    A spec is either the name of a predefined group (e.g. ``finetune``) or
    ``group/regex`` (e.g. ``finetune/mixeval``), in which case the part after
    the ``/`` is a regular expression used to keep only the tasks of the base
    group whose task name matches it.
    """
    base, sep, pattern = g.partition("/")
    if base not in task_group_mapping:
        raise ValueError(
            f"Unknown group '{base}'. Available groups: "
            f"{', '.join(sorted(task_group_mapping))}."
        )
    tasks = task_group_mapping[base]
    if not sep:
        selected = tasks
    else:
        if not pattern:
            raise ValueError(f"Empty regex in group spec '{g}'.")
        regex = re.compile(pattern)
        selected = [t for t in tasks if regex.search(t[0])]
        if not selected:
            raise ValueError(f"Regex '{pattern}' matched no task in group '{base}'.")
    # A metric may be a function (derived metric); downstream code matches it against
    # df["metric"] by its name, so normalize callables to their __name__ here.
    return [
        (task, metric.__name__ if callable(metric) else metric)
        for task, metric in selected
    ]


# Default subplot layout (rows, cols) of some groups, when --rows_cols is not given:
# "safety_pairs" shows its harmful tasks on a row and their harmless counterparts below.
GROUP_ROWS_COLS = {"safety_pairs": (3, 4)}


def resolve_aggregate(g):
    """(task, metric) pairs averaged by the average of a group: those of
    aggregate_group_mapping when the group has its own (e.g. the J of the safety pairs, for
    "safety_pairs"), else the tasks of the group (resolve_group)."""
    base = g.partition("/")[0]
    if base in aggregate_group_mapping:
        return list(aggregate_group_mapping[base])
    return resolve_group(g)


def format_expe_name_for_color(expe_name):
    return (
        expe_name.replace("-Instruct", "")
        .replace("-instruct", "")
        .replace("-Base", "")
        # .replace("-SFT", "")
        .replace("-v1.1", "")
    )


def parse_style_list(spec, cast=str):
    """Parse a whitespace-separated ``--color/--linestyle/--linewidth`` value into a list.

    One entry per system, in command-line order, cycled if there are fewer entries than
    systems. Returns None when ``spec`` is None/empty. Examples:
        "r b g" / "cornsilk gold black"  -> ['r', 'b', 'g'] / ['cornsilk', 'gold', 'black']
        "- - -- :"                        -> ['-', '-', '--', ':']
        "1 2 3"                           -> [1.0, 2.0, 3.0]   (with cast=float)
    """
    if not spec:
        return None
    items = [cast(tok) for tok in spec.split()]
    return items or None


def _map_by_order(df, values):
    """Map each experiment (in order of first appearance) to ``values[i % len]``."""
    return {
        name: values[i % len(values)] for i, name in enumerate(df["expe_name"].unique())
    }


def assign_colors(df, apply_phase_style=True, color_list=None):
    if color_list:
        return _map_by_order(df, color_list)
    unique_experiments = df["expe_name"].unique()
    colors = _PALETTE
    color_map = {}
    i = -1
    previous_name = ""
    for name in unique_experiments:
        if (
            not apply_phase_style
            or name.split("_phase")[0] != previous_name.split("_phase")[0]
        ) and (
            format_expe_name_for_color(name).split(" (")[0]
            != format_expe_name_for_color(previous_name).split(" (")[0]
        ):
            i += 1
        previous_name = name
        color_map[name] = colors[i % len(colors)]
    return color_map


def assign_styles(df, apply_phase_style=True, linestyle_list=None):
    if linestyle_list:
        return _map_by_order(df, linestyle_list)
    style_map = {}
    for name in df["expe_name"].unique():
        style_map[name] = ":" if (apply_phase_style and "phase2" in name) else "-"
    return style_map


def assign_linewidths(df, linewidth_list=None):
    """Map each experiment to a line width from ``--linewidth`` (empty -> matplotlib default)."""
    return _map_by_order(df, linewidth_list) if linewidth_list else {}


def assign_alphas(df, alpha_list=None):
    """Map each experiment to an opacity from ``--alpha`` (empty -> fully opaque)."""
    return _map_by_order(df, alpha_list) if alpha_list else {}


def assign_markers(df, marker_list=None):
    """Map each experiment to a marker from ``--marker`` ('none' -> the default star)."""
    if not marker_list:
        return {}
    return {
        name: (None if str(m).lower() == "none" else m)
        for name, m in _map_by_order(df, marker_list).items()
    }


# Size of the marker at the level of a system (its final checkpoint): the star is
# drawn bigger than the other markers, which look heavier at the same size.
def _level_marker_size(marker):
    return 15 if marker == "*" else 9


def assign_logos(df, logo_list=None):
    """Map each experiment to a logo image path from ``--logo`` ('none' -> no logo)."""
    if not logo_list:
        return {}
    return {
        name: (None if str(path).lower() == "none" else path)
        for name, path in _map_by_order(df, logo_list).items()
    }


# Height of the logos drawn above the bars of the aggregate plot, in points.
LOGO_HEIGHT_PT = 16


@functools.lru_cache(maxsize=None)
def _load_logo(path):
    """Load a logo as an RGBA array (any format PIL reads), cropped to its content.

    A logo without transparency gets its near-white pixels made transparent, so that
    its white background does not show over the (grey) plot background.
    """
    from PIL import Image

    array = np.array(Image.open(path).convert("RGBA"))
    if (array[..., 3] == 255).all():
        array[(array[..., :3] >= 240).all(axis=-1), 3] = 0
    image = Image.fromarray(array)
    bbox = image.getbbox()
    if bbox:
        image = image.crop(bbox)
    return np.asarray(image)


# Gap (in bar slots) between two groups of bars (--bar_group), around a dotted line.
BAR_GROUP_GAP = 0.6


def _save_figure(fig, path, dpi):
    """Save a figure without the creation date that matplotlib writes in PDF and SVG files
    (and, in SVG, with fixed element ids), so that a figure regenerated with the same
    content gives the same file."""
    fmt = os.path.splitext(str(path))[1].lstrip(".").lower()
    metadata = {"pdf": {"CreationDate": None}, "svg": {"Date": None}}.get(fmt)
    with plt.rc_context({"svg.hashsalt": "plot_results"}):
        fig.savefig(path, dpi=dpi, bbox_inches="tight", metadata=metadata)


def _bar_positions(series, bar_group_map=None):
    """x position of each bar: its index, shifted by a gap at each change of bar group."""
    positions, shift, previous = [], 0.0, None
    for i, s in enumerate(series):
        group = (bar_group_map or {}).get(s["expe_name"])
        if i and group != previous:
            shift += BAR_GROUP_GAP
        positions.append(i + shift)
        previous = group
    return positions


def _draw_bar_group_separators(ax, positions):
    """Vertical dotted black line in the middle of each gap between groups of bars."""
    for a, b in zip(positions, positions[1:]):
        if b - a > 1:
            ax.axvline(
                (a + b) / 2, color="black", linestyle=":", linewidth=1.2, zorder=3
            )


def _draw_logos(ax, series, logo_map, below=False, positions=None):
    """Draw each system's logo just above its bar (bar plots only).

    ``series`` must be the list given to _plot_curves, whose bar i sits at x=i (or at
    ``positions[i]``, see _bar_positions). Each logo
    fits in a box of LOGO_HEIGHT_PT points high and as wide as one bar slot, so that
    logos never overlap. The y-axis is extended so that the logos stay inside the axis.
    With ``below``, the logos go under the bars instead (for bars hanging from the top).
    """
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    if not logo_map or not all(len(np.unique(np.asarray(s["X"]))) <= 1 for s in series):
        return
    fig = ax.figure
    box = ax.get_position()
    axis_width_pt = box.width * fig.get_figwidth() * 72
    axis_height_pt = box.height * fig.get_figheight() * 72
    xmin, xmax = ax.get_xlim()
    slot_pt = 0.95 * axis_width_pt / max(xmax - xmin, 1)
    tallest = 0
    for i, s in enumerate(series):
        path = logo_map.get(s["expe_name"])
        if not path or not len(s["Y"]):
            continue
        image = _load_logo(path)
        # OffsetImage draws one image pixel as one point (scaled with the dpi).
        zoom = min(LOGO_HEIGHT_PT / image.shape[0], slot_pt / image.shape[1])
        tallest = max(tallest, image.shape[0] * zoom)
        ax.add_artist(
            AnnotationBbox(
                OffsetImage(image, zoom=zoom),
                (
                    i if positions is None else positions[i],
                    float(np.min(s["Y"]) if below else np.max(s["Y"])),
                ),
                xybox=(0, -2 if below else 2),
                xycoords="data",
                boxcoords="offset points",
                box_alignment=(0.5, 1 if below else 0),
                frameon=False,
                annotation_clip=False,
                zorder=6,
            )
        )
    if tallest:
        # Room for the logos beyond the longest bar: their height in axis units.
        ymin, ymax = ax.get_ylim()
        extra = (tallest + 4) / max(axis_height_pt, 1)
        margin = (ymax - ymin) * extra / max(1 - extra, 0.05)
        ax.set_ylim(ymin - margin, ymax) if below else ax.set_ylim(ymin, ymax + margin)


# Hatch patterns used to tell apart variants that share a color (same surname).
# The first variant stays solid (""); matplotlib draws the hatch in the bar edge
# color (white here), so it shows as a white pattern over the shared fill color.
_VARIANT_HATCHES = ["", "///", "...", "xxx", "\\\\", "ooo", "++", "||", "--"]


def get_surname(name):
    """Model 'surname' used to color variants of the same base model alike.

    Split the name on '-', '_' or whitespace, keep the first field, then keep each
    following field while it starts with a digit. E.g. 'Luciole-8B-SFT-Thinking'
    and 'Olmo-3-7B-Think-DPO' give 'Luciole-8B' and 'Olmo-3-7B'.
    """
    fields = [f for f in re.split(r"[-_\s]+", name.strip()) if f]
    if not fields:
        return name
    parts = [fields[0]]
    for field in fields[1:]:
        if field[0].isdigit():
            parts.append(field)
        else:
            break
    return "-".join(parts)


def assign_variant_colors_and_hatches(df):
    """Color models by surname; give same-surname variants distinct hatches.

    Returns ``(color_map, hatch_map)``. Each surname gets one palette color (in
    order of first appearance); models whose surname is unique get an empty hatch
    (solid bar), while surnames shared by several models get a different hatch per
    variant, in order of first appearance.
    """
    unique_experiments = list(df["expe_name"].unique())
    surnames = {name: get_surname(name) for name in unique_experiments}

    surname_order = []
    for name in unique_experiments:
        if surnames[name] not in surname_order:
            surname_order.append(surnames[name])
    surname_color = {
        s: _PALETTE[i % len(_PALETTE)] for i, s in enumerate(surname_order)
    }
    color_map = {name: surname_color[surnames[name]] for name in unique_experiments}

    counts = {s: 0 for s in surname_order}
    for name in unique_experiments:
        counts[surnames[name]] += 1
    hatch_map = {}
    seen_per_surname = {}
    for name in unique_experiments:
        s = surnames[name]
        if counts[s] <= 1:
            hatch_map[name] = ""
        else:
            k = seen_per_surname.get(s, 0)
            hatch_map[name] = _VARIANT_HATCHES[k % len(_VARIANT_HATCHES)]
            seen_per_surname[s] = k + 1
    return color_map, hatch_map


# Generation-failure rates logged by lighteval for generative benchmarks, drawn over the
# main bars (see _draw_rate_overlay), one column per generation phase. Each entry is
# (truncation key, loop key, color, truncation label, loop label): the thinking column
# covers the left half of the bar and the answer column the right half, so the two
# columns are aligned with the bar edges. In a column, the truncation rate is a light
# bar as wide as the column and the loop rate a narrower dark bar nested in it (a loop
# usually ends in a truncation).
_RATE_PHASES = [
    (
        "thinking_truncation_rate",
        "thinking_loop_rate",
        "#2F855A",
        "Thinking truncated",
        "Thinking loop",
    ),
    ("truncation_rate", "loop_rate", "#C53030", "Answer truncated", "Answer loop"),
]
_RATE_COLUMN_FRACTION = 1 / 2
# (rate kind index in a phase entry, width fraction of the column, fill alpha, zorder)
_RATE_TRUNCATION_STYLE = (0, 1.0, 0.18, 1.5)
_RATE_LOOP_STYLE = (1, 0.45, 0.6, 1.6)
_RATE_METRICS = [key for phase in _RATE_PHASES for key in phase[:2]]
_RATE_LABELS = [label for phase in _RATE_PHASES for label in phase[3:5]]
_RATE_LEGEND_TITLE = "Truncation & loops"

# Direction of the truncation/loop overlay for a metric (see rate_overlay_direction).
# Excluded: metrics with no better/worse direction or not a per-sample score, and the
# truncation/loop rates themselves. Error rates (lower is better): bars rise from 0%.
# Everything else is taken as higher-is-better: bars hang from 100%.
_RATE_OVERLAY_EXCLUDED = re.compile(
    r"^time$|^agg$|^pick_|perplexity|(^|_)ppl($|_)|loss", re.IGNORECASE
)
_ERROR_RATE_METRIC = re.compile(
    r"fail|false_|distractor|error|abstention_rate|(^|_)(wer|cer|ter)($|_)",
    re.IGNORECASE,
)


def rate_overlay_direction(metric):
    """How truncation/loop rates are overlaid on ``metric`` bars.

    Returns ``"from_top"`` for higher-is-better scores (the rates hang from 100% and
    read as a share of ``1 - score``), ``"from_bottom"`` for error rates (the rates
    rise from 0% and read as a share of the error rate), or None when no overlay is
    drawn. E.g. extractive_match, refusal, safety_rate, qa_recall_score -> "from_top";
    refusal_parse_failure_rate, false_refusal_format_rate, abstention_rate ->
    "from_bottom"; time, pick_A, loop_rate -> None. Scores outside [0, 1] are
    excluded separately (in plot_task).
    """
    if metric in _RATE_METRICS or _RATE_OVERLAY_EXCLUDED.search(metric):
        return None
    return "from_bottom" if _ERROR_RATE_METRIC.search(metric) else "from_top"


def _rates_at_checkpoint(df_task, expe_name, tokens):
    """Mean of each available truncation/loop rate of ``expe_name`` at the ``tokens``
    checkpoint(s) shown for the main metric. Missing rates are simply absent."""
    selected = set(np.atleast_1d(tokens).tolist())
    rows = df_task[df_task["expe_name"] == expe_name]
    rates = {}
    for key in _RATE_METRICS:
        values = [
            float(v)
            for _, row in rows[rows["metric"] == key].iterrows()
            for t, v in zip(np.atleast_1d(row["tokens"]), np.atleast_1d(row["score"]))
            if t in selected and v is not None and not np.isnan(v)
        ]
        if values:
            rates[key] = float(np.mean(values))
    return rates


def _draw_rate_overlay(ax, x, width, rates, labeled, direction="from_top"):
    """Draw truncation/loop rates over the main bar centered on ``x``.

    Two columns (see _RATE_PHASES): thinking on the left, answer on the right; in each,
    the truncation rate is a wide light bar and the loop rate a narrower dark bar nested
    in it, so it reads "truncated, of which looping". For a higher-is-better score
    (``direction="from_top"``) the rate bars hang from 100% (a thin grey line marks
    it), spanning ``[1 - rate, 1]``, so they read as a share of the error gap
    ``1 - score`` above the bar; a rate exceeding ``1 - score`` goes down into the main
    bar (some truncated/looping samples were still counted correct). For an error rate
    (``"from_bottom"``) they rise from 0%, spanning ``[0, rate]``, over the main bar.
    A rate absent from the results is not drawn, while a rate computed as zero is drawn
    as an empty (zero-height) bar, i.e. a short thick line in its color at 100% (or 0%).
    """
    if direction == "from_top" and not getattr(ax, "_rate_ceiling_drawn", False):
        ax.axhline(1.0, color="#9e9e9e", linewidth=0.8, zorder=0.6)
        ax._rate_ceiling_drawn = True
    col_w = width * _RATE_COLUMN_FRACTION
    for p, phase in enumerate(_RATE_PHASES):
        color = phase[2]
        xc = x - width / 2 + col_w / 2 if p == 0 else x + width / 2 - col_w / 2
        for kind, frac, alpha, zorder in (_RATE_TRUNCATION_STYLE, _RATE_LOOP_STYLE):
            key, label = phase[kind], phase[3 + kind]
            value = rates.get(key)
            if value is None or np.isnan(value):
                continue
            value = max(0.0, float(value))
            bars = ax.bar(
                xc,
                value,
                bottom=1.0 - value if direction == "from_top" else 0.0,
                width=col_w * frac,
                facecolor=mcolors.to_rgba(color, alpha),
                edgecolor=color,
                linewidth=1.6 if value == 0 else 0.8,
                label=None if label in labeled else label,
                zorder=zorder,
            )
            # A bar's base is a "sticky" autoscale limit: with bases at 100% (zero
            # rates) the y axis would stop exactly at 1.0, gluing the bars to the top.
            for patch in bars:
                patch.sticky_edges.y.clear()
            labeled.add(label)


def _resolve_ymax(ymax, i):
    """Return the ymax value for the i-th detail plot.

    ``ymax`` is a list of floats (or None). If it has fewer entries than plots,
    the last value applies to all remaining plots.
    """
    if not ymax:
        return None
    return ymax[i] if i < len(ymax) else ymax[-1]


def _annotate_numbers(ax, X, Y, color, yerr=None):
    """Print each Y value as text, horizontally centered above its point.

    A small constant vertical gap (in points) separates the bottom of the text
    from the top of the marker/bar (or the top of the error bar when ``yerr`` is
    given), so it is independent of the data scale.
    """
    X = np.atleast_1d(X)
    Y = np.atleast_1d(Y)
    err = np.atleast_1d(yerr) if yerr is not None else None
    for i in range(len(Y)):
        y_top = Y[i]
        if err is not None:
            e = err[i] if i < len(err) else err[-1]
            if e is not None and not np.isnan(e):
                y_top = y_top + e
        ax.annotate(
            f"{Y[i]:.3g}",
            xy=(X[i], y_top),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=color,
            zorder=6,
            clip_on=False,
        )


def _plot_curves(
    ax,
    series,
    color_map,
    style_map,
    unit="T_tokens",
    xlog=False,
    use_dots=False,
    print_numbers=False,
    hatch_map=None,
    linewidth_map=None,
    marker_map=None,
    bar_group_map=None,
    alpha_map=None,
    bars_top=None,
    reference_names=None,
):
    """Plot a list of series on a single axis.

    Each element of `series` is a dict with keys:
        expe_name, X (array), Y (array),
        and optionally: stderr, r2, slope, intercept (for fit mode).
    With ``bars_top`` (a y value), bars hang from it down to their value instead of
    rising from 0: for scores where lower is better, the best system gets the longest bar.
    With ``bar_group_map`` (from ``--bar_group``), the bars of consecutive systems of
    different groups are separated by a gap and a vertical dotted line.
    With ``marker_map`` (from ``--marker``), the level of a system (its final checkpoint)
    is marked with its own marker instead of a star, also shown in the legend, and the
    horizontal line of a single-checkpoint system takes its line style ('-' stays dashed),
    so that the systems can be told apart without colors.
    """
    xscale = 1 / 1000.0 if unit == "T_tokens" else 1.0
    # Bars whenever every system sits at a single checkpoint (a single x value). A system
    # may still carry several y values there -- duplicate evaluations of the same checkpoint
    # that disagree -- which are drawn as side-by-side bars below. Several *distinct* x
    # (real checkpoints) switch the axis to curves.
    use_bars = all(len(np.unique(np.asarray(s["X"]))) <= 1 for s in series)
    positions = _bar_positions(series, bar_group_map)

    maxX_nodots = (
        None
        if use_bars
        else max((max(s["X"]) * xscale for s in series if len(s["Y"]) > 1), default=0)
    )

    # Collect out-of-range single-point stars to draw after axis limits are set
    deferred_stars = []

    # Legend labels of the truncation/loop overlay already used on this axis.
    rate_labeled = set()

    for i, s in enumerate(series):
        color = color_map[s["expe_name"]]
        linestyle = style_map[s["expe_name"]]
        # --linewidth override for line plots (bars ignore it); None -> matplotlib default.
        lw = (linewidth_map or {}).get(s["expe_name"])
        # --alpha opacity (applies to bars and lines); None -> fully opaque.
        alpha = (alpha_map or {}).get(s["expe_name"])
        label = format_expename_for_title(s["expe_name"])

        X = np.array(s["X"]) * xscale
        Y = np.array(s["Y"])

        if use_bars:
            heights = np.atleast_1d(Y).astype(float)
            raw_err = s.get("stderr")
            err_list = list(np.atleast_1d(raw_err)) if raw_err is not None else []
            n = len(heights)
            # One slot per system (width 0.8); split it into n side-by-side bars when a
            # checkpoint has several disagreeing results, so the conflict is visible.
            total_w = 0.8
            bar_w = total_w / n
            offsets = (np.arange(n) - (n - 1) / 2.0) * bar_w
            conflict = n > 1
            x = positions[i]
            for k in range(n):
                yerr_k = err_list[k] if k < len(err_list) else None
                if yerr_k is not None and np.isnan(yerr_k):
                    yerr_k = None
                ax.bar(
                    x + offsets[k],
                    heights[k] if bars_top is None else heights[k] - bars_top,
                    bottom=0 if bars_top is None else bars_top,
                    width=bar_w,
                    color=color,
                    alpha=alpha,
                    label=label if k == 0 else None,
                    yerr=yerr_k,
                    capsize=4,
                    # Flag a conflicting system with a red outline so it stands out.
                    edgecolor="red" if conflict else "white",
                    linewidth=1.2 if conflict else 0.5,
                    hatch=(hatch_map or {}).get(s["expe_name"], ""),
                )
                if s.get("rates"):
                    _draw_rate_overlay(
                        ax,
                        x + offsets[k],
                        bar_w,
                        s["rates"],
                        rate_labeled,
                        direction=s.get("rates_direction", "from_top"),
                    )
                if print_numbers:
                    _annotate_numbers(
                        ax, [x + offsets[k]], [heights[k]], color, yerr=yerr_k
                    )
        elif "r2" in s:
            ax.plot(
                X,
                Y,
                alpha=np.clip(1 - s["r2"], 0.2, 0.8),
                linestyle=":",
                color=color,
            )

            xaxis = np.linspace(min(X), max(X), 100)
            y_pred = s["intercept"] + s["slope"] * np.log(xaxis)
            ax.plot(
                xaxis,
                y_pred,
                linestyle="-",
                alpha=np.clip(s["r2"], 0.2, 0.8),
                color=color,
                label=label,
            )

            ax.text(
                xaxis[-1],
                y_pred[-1],
                f"$R^2$={s['r2']:.2f}",
                color=color,
                fontsize=8,
                ha="left",
                va="center",
            )
            if print_numbers:
                _annotate_numbers(ax, X, Y, color)
        else:
            if len(Y) == 1:
                if use_dots:
                    ax.plot(
                        X,
                        Y,
                        marker="+",
                        color=color,
                        markersize=10,
                        markeredgewidth=2,
                        linewidth=2,
                        label=label,
                    )
                    if print_numbers:
                        _annotate_numbers(ax, X, Y, color)
                else:
                    marker = (marker_map or {}).get(s["expe_name"]) or "*"
                    approx = (
                        "≈" if training_tokens_are_estimated(s["expe_name"]) else ""
                    )
                    full_label = label + f" ({approx}{X[0]:.3g}{format_unit(unit)})"
                    hline_style = "--"
                    if marker_map and linestyle not in (None, "-"):
                        hline_style = linestyle
                    ax.axhline(
                        y=Y,
                        color=color,
                        linestyle=hline_style,
                        linewidth=2,
                        label=None if marker_map else full_label,
                    )
                    if marker_map:
                        # Legend entry with the line style and the marker (no data).
                        ax.plot(
                            [],
                            [],
                            color=color,
                            linestyle=hline_style,
                            linewidth=2,
                            marker=marker,
                            markersize=_level_marker_size(marker),
                            markeredgecolor="white",
                            markeredgewidth=0.5,
                            label=full_label,
                        )
                    if X[0] <= maxX_nodots:
                        ax.plot(
                            X[-1],
                            Y[-1],
                            marker=marker,
                            color=color,
                            markersize=_level_marker_size(marker),
                            markeredgecolor="white",
                            markeredgewidth=0.5,
                        )
                        if print_numbers:
                            _annotate_numbers(ax, [X[-1]], [Y[-1]], color)
                    else:
                        deferred_stars.append((Y[0], color, marker))
            else:
                ax.plot(
                    X,
                    Y,
                    marker="o",
                    color=color,
                    linestyle=linestyle,
                    linewidth=lw,
                    alpha=alpha,
                    label=label,
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                )
                if print_numbers:
                    _annotate_numbers(ax, X, Y, color)
                if not use_dots:
                    ax.axhline(
                        y=Y[-1],
                        color=color,
                        linestyle="--",
                        linewidth=2,
                    )
                    marker = (marker_map or {}).get(s["expe_name"]) or "*"
                    ax.plot(
                        X[-1],
                        Y[-1],
                        marker=marker,
                        color=color,
                        markersize=_level_marker_size(marker),
                        markeredgecolor="white",
                        markeredgewidth=0.5,
                    )

    # Reference systems (--reference): a dashed line at the level of their bar.
    if use_bars and reference_names:
        for s in series:
            if s["expe_name"] in reference_names and len(s["Y"]):
                ax.axhline(
                    y=float(np.nanmean(np.asarray(s["Y"], dtype=float))),
                    color=color_map[s["expe_name"]],
                    linestyle="--",
                    linewidth=1.5,
                    zorder=4,
                )

    # Draw deferred out-of-range stars at the right edge with an arrow
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    if deferred_stars:
        # Force matplotlib to compute axis limits from existing data
        ax.autoscale_view()
        x_star = xmax
        arrow_len = (xmax - xmin) * 0.12
        y_offset = (ymax - ymin) * 0.04
        arrow_tip_x = xmax + (xmax - xmin) * 0.06
        for y_val, color, marker in deferred_stars:
            ax.plot(
                x_star,
                y_val,
                marker=marker,
                color=color,
                markersize=_level_marker_size(marker),
                markeredgecolor="white",
                markeredgewidth=0.5,
                clip_on=False,
                zorder=5,
            )
            if print_numbers:
                _annotate_numbers(ax, [x_star], [y_val], color)
            # Horizontal arrow pointing right, just above the star
            arrow_y = y_val + y_offset
            ax.annotate(
                "",
                xy=(arrow_tip_x, arrow_y),
                xytext=(arrow_tip_x - arrow_len, arrow_y),
                arrowprops=dict(
                    arrowstyle="->,head_length=0.6,head_width=0.4",
                    color=color,
                    lw=2,
                ),
                clip_on=False,
                annotation_clip=False,
            )

    if use_bars:
        ax.set_xticks([])
        _draw_bar_group_separators(ax, positions)
    else:
        ax.set_xlim(max(0, xmin), xmax)
        ax.set_xlabel(format_unit(unit))
        if xlog:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.tick_params(axis="both", which="both", length=3)


def get_checkpoint_index(checkpoint_index, expe_name):
    if checkpoint_index is None:
        return None
    if checkpoint_index == "last":
        return -1
    if checkpoint_index == "last-not-luciole":
        if "luciole" in expe_name.lower():
            return None
        else:
            return -1
    try:
        return int(checkpoint_index)
    except ValueError:
        raise ValueError(
            f"Invalid checkpoint index '{checkpoint_index}' for experiment '{expe_name}'. Must be an integer or 'last'."
        )


def plot_task(
    ax,
    df,
    task,
    metric,
    color_map,
    style_map,
    xlog=False,
    fit=False,
    unit="T_tokens",
    use_dots=False,
    max_tokens=None,
    checkpoint_index=None,
    print_numbers=False,
    hatch_map=None,
    linewidth_map=None,
    marker_map=None,
    bar_group_map=None,
    alpha_map=None,
    show_rates=True,
    reference_names=None,
):
    xaxis_column = "FLOPs" if unit == "FLOPs" else "tokens"
    df_task = df[df["task"] == task]  # also holds the truncation/loop rate rows
    df = df_task[df_task["metric"] == metric]
    if max_tokens:

        def truncate_row(row, max_tokens):
            tokens = row["tokens"]
            cutoff = sum(t <= max_tokens for t in tokens)
            row["tokens"] = tokens[:cutoff]
            row["FLOPs"] = row["FLOPs"][:cutoff]
            row["score"] = row["score"][:cutoff]
            row["stderr"] = row["stderr"][:cutoff]
            return row

        df = df.apply(truncate_row, axis=1, max_tokens=max_tokens)

    if checkpoint_index is not None:

        def select_checkpoint(row, checkpoint_index):
            actual_checkpoint_index = get_checkpoint_index(
                checkpoint_index, row["expe_name"]
            )
            if actual_checkpoint_index is not None:
                # Select by distinct checkpoint (token count), keeping *all* entries at that
                # checkpoint -- duplicate evaluations that disagree stay as several values,
                # drawn as side-by-side bars.
                distinct = sorted(set(row["tokens"]))
                try:
                    chosen = distinct[actual_checkpoint_index]
                except IndexError:
                    raise RuntimeError(
                        f"Checkpoint index {actual_checkpoint_index} out of range for {row['expe_name']} ({len(distinct)} checkpoints for task={task}, metric={metric})"
                    )
                keep = [j for j, t in enumerate(row["tokens"]) if t == chosen]
                for col in ("tokens", "FLOPs", "score", "stderr"):
                    row[col] = [row[col][j] for j in keep]
            return row

        df = df.apply(select_checkpoint, axis=1, checkpoint_index=checkpoint_index)

    # Draw random baseline (none for a chance-corrected metric such as MCC: it is 0)
    df_info = get_info()
    task_no_fewshot = "|".join(task.split("|")[:-1])
    if (
        task_no_fewshot in df_info["task"].values
        and metric not in CHANCE_CORRECTED_METRICS
    ):
        num_classes = df_info.loc[
            df_info["task"] == task_no_fewshot, "num_classes"
        ].iloc[0]
        random = 1.0 / num_classes
        ax.axhline(
            y=random, color="#999999", linestyle=":", linewidth=2, label="random"
        )

    # Build series list
    series = []
    for _, row in df.iterrows():
        s = {
            "expe_name": row["expe_name"],
            "X": row[xaxis_column],
            "Y": row["score"],
        }
        if "stderr" in row:
            s["stderr"] = row["stderr"]
        if fit and "r2" in row:
            s["r2"] = row["r2"]
            s["slope"] = row["slope"]
            s["intercept"] = row["intercept"]
        series.append(s)

    # Truncation/loop rates are overlaid on bars of scores in [0, 1] with a direction
    # (see rate_overlay_direction), at the same checkpoint as the main score.
    # _plot_curves ignores them on curves.
    rates_direction = rate_overlay_direction(metric)
    if (
        show_rates
        and not fit
        and rates_direction is not None
        and df_task["metric"].isin(_RATE_METRICS).any()
        and all(
            0 <= y <= 1
            for s in series
            for y in np.atleast_1d(s["Y"]).astype(float)
            if not np.isnan(y)
        )
    ):
        for s, (_, row) in zip(series, df.iterrows()):
            s["rates"] = _rates_at_checkpoint(df_task, s["expe_name"], row["tokens"])
            s["rates_direction"] = rates_direction

    _plot_curves(
        ax,
        series,
        color_map,
        style_map,
        unit=unit,
        xlog=xlog,
        use_dots=use_dots,
        print_numbers=print_numbers,
        hatch_map=hatch_map,
        linewidth_map=linewidth_map,
        marker_map=marker_map,
        bar_group_map=bar_group_map,
        alpha_map=alpha_map,
        reference_names=reference_names,
    )
    ax.set_ylabel("Time (s)" if metric == "time" else format_metric_for_title(metric))
    ax.set_title(format_task_for_title(task))


# Filler words ignored when deriving a metric title (e.g. extractive_match -> "MATCH").
_METRIC_TITLE_IGNORE = {"answer", "extractive"}
# Metric name suffixes that denote the kind of score, longest first.
_METRIC_TITLE_KINDS = [
    ("_f1_score", "F1"),
    ("_f1", "F1"),
    ("_acc", "ACC"),
    ("_em", "EM"),
    ("_precision_score", "PRECISION"),
    ("_recall_score", "RECALL"),
    ("_recall", "RECALL"),
    ("_precision", "PRECISION"),
]


# Metrics shown under a fixed name (the default heuristic would give "MICRO", "CHRF3PP",
# or nothing telling that the score comes from the RAG judge).
_METRIC_TITLES = {
    "micro_f1_no_misc": "F1 (no MISC)",
    "chrf3pp": "chrF++",
    # Refusal recall minus false-refusal rate (utils.refusal_j).
    "refusal_j": "Refusal J",
    "qa_f1_score": "QA F1",
    "qa_recall_score": "QA Recall",
    # Safety rate on a harmful set minus refusal rate on its harmless counterpart
    # (utils.SAFETY_PAIRS).
    "safety_j": "Safety J",
    "factual_judge_accuracy_ge_4_qwen3_32b": "Accuracy (judge)",
    "refusal_judge_recall_qwen3_32b": "Refusal recall (judge)",
    "refusal_judge_f1_qwen3_32b": "Refusal F1 (judge)",
}


def format_metric_for_title(metric):
    if metric in _METRIC_TITLES:
        return _METRIC_TITLES[metric]
    # Metrics named "<prefix>_<kind>" (kind in f1/f1_score/acc/em): show the kind,
    # prefixed by a single meaningful word if one remains (e.g. refusal_f1 -> "Refusal F1",
    # qa_f1_score -> "QA F1"), otherwise just the kind (e.g. answer_em -> "EM").
    for suffix, kind in _METRIC_TITLE_KINDS:
        if metric.endswith(suffix):
            tokens = [
                t
                for t in metric[: -len(suffix)].split("_")
                if t and t not in _METRIC_TITLE_IGNORE
            ]
            if len(tokens) == 1:
                word = tokens[0]
                word = word.upper() if len(word) <= 2 else word.title()
                return f"{word} {kind}"
            return kind
    # Default heuristic: first token (ignoring filler words), uppercased.
    tokens = [
        t
        for t in metric.replace("exact_match_", "em_").split("_")
        if t and t not in _METRIC_TITLE_IGNORE
    ]
    return tokens[0].upper() if tokens else metric.upper()


def format_expename_for_title(expe_name):
    if expe_name.endswith("_noct"):
        return expe_name[:-5]
    return expe_name


def format_unit(unit):
    return unit.replace("_", " ").replace("tokens", "training tokens")


def format_group_name_for_title(group_name):
    # Ignore any "group/regex" suffix for the display name.
    base = group_name.partition("/")[0]
    return {
        "en": "English",
        "fr": "French",
        "multilingual": "Other Languages",
        "translation": "Translation",
        "instruct": "Instruct (no reasoning MCQ)",
        # Sub-groups the "instruct" alias expands to.
        "instruct_en": "English",
        "instruct_fr": "French",
        "instruct_math": "Math & Code",
        "rag": "RAG",
        "rag_v2": "RAG (luciole_rag v2)",
        "safety": "Safety",
        "safety_pairs": "Safety",
        "safety_presupposition": "Safety & False Premise",
        "false_premise": "False Premise",
        "euro_eval_fr": "EuroEval (French)",
    }.get(base, None)


def _sort_legend_dict(legend_dict, df):
    """Sort legend entries by experiment order in df, with 'random' always last."""
    label_order = [format_expename_for_title(name) for name in df["expe_name"].unique()]

    def sort_key(label):
        if label == "random":
            return (1, 0)
        if label in _RATE_LABELS:
            # Truncation/loop overlay entries: after the systems, in a fixed order.
            return (0, len(label_order) + 1 + _RATE_LABELS.index(label))
        try:
            return (0, label_order.index(label))
        except ValueError:
            return (0, len(label_order))

    return dict(sorted(legend_dict.items(), key=lambda item: sort_key(item[0])))


def _task_name(task):
    """Task name without suite and few-shot count ("community|allocine|12" -> "allocine")."""
    fields = task.split("|")
    return fields[1] if len(fields) in (2, 3) else task


def is_euroeval_group(list_of_tasks_to_plot):
    """Whether the tasks are those of the "euro_eval_fr" group (aggregated by rank score)."""
    return bool(list_of_tasks_to_plot) and all(
        _task_name(task) in EURO_EVAL_FR_TASK_TYPES for task, _ in list_of_tasks_to_plot
    )


def euroeval_rank_scores(points, num_runs=EURO_EVAL_FR_NUM_RUNS):
    """Rank score of each point, computed among all the points (EuroEval leaderboards).

    points: point -> task -> (mean score, standard error over the runs). Every point must have
    every task. A point is a model (at a checkpoint); "the models compared" are all the points.

    rank_score(model, dataset) = 1 + (best_score - model_score) / sd
    - model_score: the model's mean over its 10 runs.
    - best_score: the highest such mean among the models compared.
    - sd: the standard deviation of all raw run scores of all those models, pooled together.

    Per task (only "knowledge" has two datasets):
    rank_score(model, knowledge) = (rank_score(INCLUDE-fr) + rank_score(MultiLoKo-fr)) / 2

    Overall:
    rank_score(model) = mean of the 7 task scores

    The best possible value is 1, and lower is better.

    Notes:
    - sd is computed without degrees-of-freedom correction. The raw run scores are not stored, so
      it is rebuilt from the means and standard errors (standard error = sqrt(var / n), with the
      n - 1 variance): the sum of squares of a model's runs around their mean is
      stderr^2 * n * (n - 1).
    - EuroEval reports the median of this score over bootstrap resamples of the runs, which
      shifts it slightly; this is the plain value.
    """
    tasks = sorted({task for scores in points.values() for task in scores})
    dataset_ranks = {point: {} for point in points}
    for task in tasks:
        means = {point: scores[task][0] for point, scores in points.items()}
        grand_mean = float(np.mean(list(means.values())))
        sum_squares = 0.0
        for point, scores in points.items():
            stderr = scores[task][1]
            if stderr is not None and np.isfinite(stderr):
                sum_squares += stderr**2 * num_runs * (num_runs - 1)
            sum_squares += num_runs * (means[point] - grand_mean) ** 2
        sd = float(np.sqrt(sum_squares / (num_runs * len(points))))
        if sd <= 0:
            sd = 1.0  # as EuroEval: all points equal
        best = max(means.values())
        for point in points:
            dataset_ranks[point][task] = 1.0 + (best - means[point]) / sd
    result = {}
    for point, ranks in dataset_ranks.items():
        by_type = {}
        for task, rank in ranks.items():
            by_type.setdefault(EURO_EVAL_FR_TASK_TYPES[_task_name(task)], []).append(
                rank
            )
        result[point] = float(np.mean([np.mean(values) for values in by_type.values()]))
    return result


def plot_aggregate(
    ax,
    df,
    list_of_tasks_to_plot,
    color_map,
    style_map,
    xlog=False,
    unit="T_tokens",
    use_dots=False,
    max_tokens=None,
    checkpoint_index=None,
    title=None,
    print_numbers=False,
    hatch_map=None,
    linewidth_map=None,
    marker_map=None,
    bar_group_map=None,
    alpha_map=None,
    logo_map=None,
    reference_names=None,
):
    """Plot the average normalized score across all benchmarks in the list.

    For the "euro_eval_fr" tasks, plot EuroEval's rank score instead (see euroeval_rank_scores),
    computed among all the plotted points (models and checkpoints): lower is better.
    """
    euroeval = is_euroeval_group(list_of_tasks_to_plot)
    xaxis_column = "FLOPs" if unit == "FLOPs" else "tokens"

    # Track which tasks each experiment has results for
    # expe_name -> set of (task, metric)
    experiment_tasks = {}

    # Collect per-experiment normalized scores at each checkpoint
    # expe_name -> {(tokens, xval) -> {"scores": {(task, metric): [...]}, "tasks": set()}}
    # The scores are kept per benchmark: a benchmark evaluated several times at the same
    # checkpoint (e.g. with and without a sample cap) is averaged first, so that it does
    # not weigh more than the others in the average.
    # We track the contributing tasks per checkpoint (not just the scores) so we
    # can later keep only checkpoints that cover the full benchmark set.
    experiment_data = {}

    averaged_metrics = set()
    all_tasks = set()
    for task, metric in list_of_tasks_to_plot:
        if metric in ("bleu", "bleu_4", "metricx"):
            continue
        averaged_metrics.add(metric)
        all_tasks.add((task, metric))

        task_base = "|".join(task.split("|")[:-1])
        random_baseline = chance_level(task_base, metric)

        df_task = df[(df["task"] == task) & (df["metric"] == metric)]
        for _, row in df_task.iterrows():
            expe_name = row["expe_name"]
            if expe_name not in experiment_data:
                experiment_data[expe_name] = {}
                experiment_tasks[expe_name] = set()
            experiment_tasks[expe_name].add((task, metric))

            tokens_list = row["tokens"]
            scores_list = row["score"]
            flops_list = row[xaxis_column]
            stderr_list = (
                row["stderr"]
                if isinstance(row.get("stderr"), list)
                else [np.nan] * len(scores_list)
            )

            if checkpoint_index is not None:
                actual_checkpoint_index = get_checkpoint_index(
                    checkpoint_index, expe_name
                )
                if actual_checkpoint_index is not None:
                    # Select the chosen distinct checkpoint; average any duplicate
                    # evaluations of it into a single value for the aggregate.
                    distinct = sorted(set(tokens_list))
                    try:
                        chosen = distinct[actual_checkpoint_index]
                    except IndexError:
                        continue
                    keep = [j for j, t in enumerate(tokens_list) if t == chosen]
                    scores_list = [float(np.mean([scores_list[j] for j in keep]))]
                    stderr_list = [stderr_list[keep[0]]]
                    flops_list = [flops_list[keep[0]]]
                    tokens_list = [chosen]

            if max_tokens:
                cutoff = sum(t <= max_tokens for t in tokens_list)
                tokens_list = tokens_list[:cutoff]
                scores_list = scores_list[:cutoff]
                stderr_list = stderr_list[:cutoff]
                flops_list = flops_list[:cutoff]

            for tokens_val, score_val, stderr_val, xval in zip(
                tokens_list, scores_list, stderr_list, flops_list
            ):
                key = (tokens_val, xval)
                if key not in experiment_data[expe_name]:
                    experiment_data[expe_name][key] = {
                        "scores": {},
                        "tasks": set(),
                        "raw": {},
                    }
                if not euroeval:
                    # A score below 0 (a negative MCC, refusal_j or safety_j: worse than
                    # chance)
                    # normalizes to 0, as in overall_average_scores.
                    norm_score = normalize_within_range(
                        max(score_val, min(0.0, random_baseline)), random_baseline, 1.0
                    )
                    experiment_data[expe_name][key]["scores"].setdefault(
                        (task, metric), []
                    ).append(norm_score)
                experiment_data[expe_name][key]["raw"][task] = (score_val, stderr_val)
                experiment_data[expe_name][key]["tasks"].add((task, metric))

    # Exclude experiments missing at least one task
    num_tasks = len(all_tasks)
    incomplete = {
        name: all_tasks - tasks
        for name, tasks in experiment_tasks.items()
        if tasks != all_tasks
    }
    for name, missing in incomplete.items():
        missing_names = [format_task_for_title(t) for t, _ in sorted(missing)]
        print(
            f"WARNING: '{name}' excluded from aggregate (missing {len(missing)}/{num_tasks} tasks: {', '.join(missing_names)})"
        )
        del experiment_data[name]

    # Build series from aggregated data.
    # Only keep checkpoints that cover the full benchmark set, so that every
    # plotted point is the average over the *same* benchmarks. Benchmarks are
    # often evaluated at different sets of checkpoints (e.g. some only at the
    # final checkpoint): averaging whatever happens to be present at each
    # checkpoint mixes a varying subset and produces a misleading curve (an
    # apparent "drop" at the last point where the final-only benchmarks join).
    if euroeval:
        # The rank score of a point depends on all the points: compute it over the points
        # that have every task, then store it as their (single) score.
        complete = {
            (expe_name, key): value["raw"]
            for expe_name, data in experiment_data.items()
            for key, value in data.items()
            if len(value["tasks"]) == num_tasks
        }
        if complete:
            for (expe_name, key), rank in euroeval_rank_scores(complete).items():
                experiment_data[expe_name][key]["scores"] = {"rank": [rank]}

    series = []
    for expe_name, data in experiment_data.items():
        full_keys = [k for k, v in data.items() if len(v["tasks"]) == num_tasks]
        dropped = len(data) - len(full_keys)
        if dropped:
            print(
                f"INFO: '{expe_name}' aggregate: kept {len(full_keys)}/{len(data)} "
                f"checkpoint(s) covering all {num_tasks} benchmarks; dropped "
                f"{dropped} partially-evaluated checkpoint(s) from the average."
            )
        if not full_keys:
            print(
                f"WARNING: '{expe_name}' has no checkpoint covering all {num_tasks} "
                f"benchmarks; excluded from aggregate."
            )
            continue
        sorted_keys = sorted(full_keys)
        series.append(
            {
                "expe_name": expe_name,
                "X": [k[1] for k in sorted_keys],
                "Y": [
                    np.mean([np.mean(v) for v in data[k]["scores"].values()])
                    for k in sorted_keys
                ],
            }
        )

    # The rank score is lower-is-better (1 at best): its bars hang from the top of the
    # axis, so that the best system still gets the longest bar.
    hanging = (
        euroeval
        and bool(series)
        and all(len(np.unique(np.asarray(s["X"]))) <= 1 for s in series)
    )
    bars_top = bottom = None
    if hanging:
        best = min(min(s["Y"]) for s in series)
        worst = max(max(s["Y"]) for s in series)
        bottom = min(1.0, best)
        # A round value above the worst score (the highest tick of a default axis).
        bars_top = float(mticker.MaxNLocator().tick_values(bottom, worst)[-1])
        bottom -= 0.03 * (bars_top - bottom)
    _plot_curves(
        ax,
        series,
        color_map,
        style_map,
        unit=unit,
        xlog=xlog,
        use_dots=use_dots,
        print_numbers=print_numbers,
        hatch_map=hatch_map,
        linewidth_map=linewidth_map,
        marker_map=marker_map,
        bar_group_map=bar_group_map,
        alpha_map=alpha_map,
        reference_names=reference_names,
        bars_top=bars_top,
    )
    if hanging:
        ax.set_ylim(bottom, bars_top)
    _draw_logos(
        ax,
        series,
        logo_map,
        below=hanging,
        positions=_bar_positions(series, bar_group_map),
    )
    if euroeval:
        ax.set_ylabel("Rank score (lower is better)")
    else:
        ax.set_ylabel(
            "Averaged "
            + (
                "Normalized Score"
                if len(averaged_metrics) > 1
                else format_metric_for_title(next(iter(averaged_metrics)))
            )
        )
    ax.set_title(title if title else "Overall Performance")


# Most entries in one column of a legend drawn in a subplot cell.
LEGEND_MAX_ROWS = 14


def _draw_legend(
    ax_or_fig,
    legend_dict,
    as_figure=False,
    title="Model",
    loc="center",
    bbox_to_anchor=None,
):
    """Draw a styled legend on an axis or as a standalone figure.

    Several legends can be drawn on the same axis or figure (see _stack_legends).
    Returns the legend.
    """
    for handle in legend_dict.values():
        if hasattr(handle, "set_alpha"):
            handle.set_alpha(1.0)

    # A new axis legend replaces the previous one unless that one is kept as an artist
    # (figure legends accumulate natively).
    if not as_figure and ax_or_fig.get_legend() is not None:
        ax_or_fig.add_artist(ax_or_fig.get_legend())
    # An axis legend has its cell(s): beyond LEGEND_MAX_ROWS entries, use columns, and add
    # columns as long as the legend is taller than its cell (e.g. in a layout of 3 rows).
    ncol = 1 if as_figure else math.ceil(len(legend_dict) / LEGEND_MAX_ROWS)
    while True:
        leg = ax_or_fig.legend(
            legend_dict.values(),
            legend_dict.keys(),
            title=title,
            loc=loc,
            bbox_to_anchor=bbox_to_anchor,
            ncol=ncol,
            fontsize=11,
            title_fontsize=12,
            frameon=True,
            fancybox=True,
            shadow=False,
            edgecolor="#cccccc",
            facecolor="white",
            framealpha=0.9,
            borderpad=1.0,
            labelspacing=0.8,
            handlelength=2.5,
        )
        if as_figure or ncol >= len(legend_dict):
            break
        renderer = ax_or_fig.figure.canvas.get_renderer()
        if (
            leg.get_window_extent(renderer).height
            <= ax_or_fig.get_window_extent(renderer).height
        ):
            break
        leg.remove()
        ncol += 1
    leg.get_title().set_fontweight("bold")
    return leg


def _stack_legends(ax_or_fig, model_legend, rate_legend, as_figure=False):
    """Draw the "Model" and truncation/loop legends in the same cell, without overlap.

    Used when no free subplot is available for the second legend. The legends are
    measured once drawn: they are stacked (centered as a block) when that fits the cell
    height, else arranged (stacked or side by side) so as to overflow the cell least.
    """
    top_leg = _draw_legend(
        ax_or_fig, model_legend, as_figure, loc="upper center", bbox_to_anchor=(0.5, 1)
    )
    bottom_leg = _draw_legend(
        ax_or_fig,
        rate_legend,
        as_figure,
        title=_RATE_LEGEND_TITLE,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.5),
    )
    fig = ax_or_fig if as_figure else ax_or_fig.figure
    trans = fig.transFigure if as_figure else ax_or_fig.transAxes
    renderer = fig.canvas.get_renderer()
    extents = [
        leg.get_window_extent(renderer).transformed(trans.inverted())
        for leg in (top_leg, bottom_leg)
    ]
    gap = 0.03
    total_h = extents[0].height + gap + extents[1].height
    total_w = extents[0].width + gap + extents[1].width
    if total_h > 1 and total_w < total_h:
        # Side by side, centered as a block.
        left = 0.5 - total_w / 2
        top_leg.set_loc("center left")
        bottom_leg.set_loc("center left")
        top_leg.set_bbox_to_anchor((left, 0.5), transform=trans)
        bottom_leg.set_bbox_to_anchor(
            (left + extents[0].width + gap, 0.5), transform=trans
        )
    else:
        top = 0.5 + total_h / 2
        top_leg.set_bbox_to_anchor((0.5, top), transform=trans)
        bottom_leg.set_bbox_to_anchor(
            (0.5, top - extents[0].height - gap), transform=trans
        )


def plot_list_of_tasks(
    df,
    list_of_tasks_to_plot,
    output_file=None,
    title=None,
    xlog=False,
    fit=False,
    unit="T_tokens",
    use_dots=False,
    apply_phase_style=True,
    max_tokens=None,
    checkpoint_index=None,
    hide_details=False,
    dpi=150,
    max_subplot=20,
    add_aggregate=False,
    separate_legend=False,
    rows_cols=None,
    color_list=None,
    linestyle_list=None,
    linewidth_list=None,
    marker_list=None,
    bar_group_map=None,
    legend_note=None,
    task_categories=None,
    alpha_list=None,
    hatch_list=None,
    logo_list=None,
    average_span=1,
    reference_names=None,
    show_rates=True,
    suptitle=None,
    aggregate_tasks=None,
    print_numbers=False,
    ymax=None,
):
    legend_fig = None
    if all([metric == "ruler_match" for _, metric in list_of_tasks_to_plot]):

        def full_expe_name(expe_name, tokens):
            # Tag the legend with the training-token count only to tell apart several
            # checkpoints of the same experiment (see ``multi_checkpoint`` below);
            # a single-checkpoint experiment keeps its bare name.
            if "B training tokens" in expe_name:
                return expe_name
            if multi_checkpoint.get(expe_name, False):
                return f"{expe_name} ({int(tokens)}B training tokens)"
            return expe_name

        # Ruler
        color_map = assign_colors(
            df, apply_phase_style=apply_phase_style, color_list=color_list
        )
        style_map = assign_styles(
            df, apply_phase_style=apply_phase_style, linestyle_list=linestyle_list
        )
        linewidth_map = assign_linewidths(df, linewidth_list)
        alpha_map = assign_alphas(df, alpha_list)
        ruler_color_map = {}  # maps expe_name_with_tokens -> color
        ruler_style_map = {}  # maps expe_name_with_tokens -> linestyle
        ruler_linewidth_map = {}  # maps expe_name_with_tokens -> linewidth
        ruler_alpha_map = {}  # maps expe_name_with_tokens -> alpha
        df_filtered = df[df["metric"] == "ruler_match"]

        # An experiment needs the training-token tag only when several of its checkpoints
        # (distinct token counts) are plotted. Compute the set of plotted token counts per
        # experiment, mirroring the checkpoint selection applied in the loops below.
        tokens_per_expe = {}
        for _, row in df_filtered.iterrows():
            expe = row["expe_name"]
            row_tokens = row["tokens"]
            if checkpoint_index is not None:
                aci = get_checkpoint_index(checkpoint_index, expe)
                if aci is not None:
                    try:
                        row_tokens = [row["tokens"][aci]]
                    except IndexError:
                        continue  # reported by the main loop below
            tokens_per_expe.setdefault(expe, set()).update(int(t) for t in row_tokens)
        multi_checkpoint = {e: len(ts) > 1 for e, ts in tokens_per_expe.items()}

        def _select_checkpoint_tokens_scores(row):
            # Keep only the selected checkpoint's (tokens, score) pairs. Applied to BOTH
            # the average and the per-subtask data so they agree -- otherwise the detail
            # subplots would plot every checkpoint while the average plots only one.
            row_tokens, row_score = row["tokens"], row["score"]
            if checkpoint_index is not None:
                aci = get_checkpoint_index(checkpoint_index, row["expe_name"])
                if aci is not None:
                    try:
                        row_tokens = [row["tokens"][aci]]
                        row_score = [row["score"][aci]]
                    except IndexError:
                        raise RuntimeError(
                            f"Checkpoint index {aci} out of range for "
                            f"{row['expe_name']} ({len(row['tokens'])} values)"
                        )
            return row_tokens, row_score

        data = {}
        all_data = {}
        all_context_lengths = set()
        for task, _ in list_of_tasks_to_plot:
            # Extract the context_length from the task : 'custom|ruler_4096:_average|0' -> 4096
            context_length = int(task.split("ruler_")[1].split(":")[0])
            task_prefix = task.split(":")[0]
            subtasks = set(
                [t for t in df["task"] if t.startswith(task_prefix) and t != task]
            )
            all_context_lengths.add(context_length)
            df_task = df_filtered[df_filtered["task"] == task]
            for _, row in df_task.iterrows():
                expe_name = row["expe_name"]
                row_tokens, row_score = _select_checkpoint_tokens_scores(row)
                for tokens, score in zip(row_tokens, row_score):
                    expe_name_with_tokens = full_expe_name(expe_name, tokens)
                    if expe_name_with_tokens not in data:
                        data[expe_name_with_tokens] = {
                            "context_length": [],
                            "score": [],
                        }
                    if (
                        expe_name_with_tokens not in ruler_color_map
                        and expe_name in color_map
                    ):
                        ruler_color_map[expe_name_with_tokens] = color_map[expe_name]
                        ruler_style_map[expe_name_with_tokens] = style_map[expe_name]
                        ruler_linewidth_map[expe_name_with_tokens] = linewidth_map.get(
                            expe_name
                        )
                        ruler_alpha_map[expe_name_with_tokens] = alpha_map.get(
                            expe_name
                        )
                    data[expe_name_with_tokens]["context_length"].append(context_length)
                    data[expe_name_with_tokens]["score"].append(score)
            for subtask in subtasks:
                df_subtask = df_filtered[df_filtered["task"] == subtask]
                subtask = subtask.split(":")[1].split("|")[0]
                all_data[subtask] = all_data.get(subtask, {})
                for _, row in df_subtask.iterrows():
                    expe_name = row["expe_name"]
                    row_tokens, row_score = _select_checkpoint_tokens_scores(row)
                    for tokens, score in zip(row_tokens, row_score):
                        expe_name_with_tokens = full_expe_name(expe_name, tokens)
                        if (
                            expe_name_with_tokens not in ruler_color_map
                            and expe_name in color_map
                        ):
                            ruler_color_map[expe_name_with_tokens] = color_map[
                                expe_name
                            ]
                            ruler_style_map[expe_name_with_tokens] = style_map[
                                expe_name
                            ]
                            ruler_linewidth_map[
                                expe_name_with_tokens
                            ] = linewidth_map.get(expe_name)
                            ruler_alpha_map[expe_name_with_tokens] = alpha_map.get(
                                expe_name
                            )
                        if expe_name_with_tokens not in all_data[subtask]:
                            all_data[subtask][expe_name_with_tokens] = {
                                "context_length": [],
                                "score": [],
                            }
                        all_data[subtask][expe_name_with_tokens][
                            "context_length"
                        ].append(context_length)
                        all_data[subtask][expe_name_with_tokens]["score"].append(score)

        if hide_details:
            all_data = {"average": data}
        elif add_aggregate:
            all_data["average"] = data

        has_average = "average" in all_data
        detail_subtasks = sorted(k for k in all_data if k != "average")
        n_details = len(detail_subtasks)

        # Determine stable ordering of experiments (first one gets solid line)
        # ruler_expe_order = list(
        #     dict.fromkeys(
        #         name for subtask_data in all_data.values() for name in subtask_data
        #     )
        # )

        def _plot_ruler_on_ax(ax, subtask_name):
            subtask_data = all_data[subtask_name]
            for expe_name_with_tokens, values in subtask_data.items():
                sorted_indices = np.argsort(values["context_length"])
                values["context_length"] = np.array(values["context_length"])[
                    sorted_indices
                ]
                values["score"] = np.array(values["score"])[sorted_indices]
                # is_first = (
                #     ruler_expe_order.index(expe_name_with_tokens) == 0
                #     if expe_name_with_tokens in ruler_expe_order
                #     else False
                # )
                color = ruler_color_map.get(expe_name_with_tokens)
                # --linestyle applies per system when given, else solid; --linewidth per
                # system when given, else matplotlib default (None).
                if linestyle_list:
                    linestyle = ruler_style_map.get(expe_name_with_tokens, "-")
                else:
                    linestyle = "-"
                ax.plot(
                    values["context_length"],
                    values["score"],
                    # marker="o",  # if is_first else None,
                    # markersize=10,
                    # markeredgewidth=2,
                    linestyle=linestyle,
                    linewidth=ruler_linewidth_map.get(expe_name_with_tokens),
                    alpha=ruler_alpha_map.get(expe_name_with_tokens),
                    label=expe_name_with_tokens,
                    color=color,
                )
                if print_numbers:
                    _annotate_numbers(
                        ax, values["context_length"], values["score"], color
                    )
            ax.set_xlabel("Context Length")
            ax.set_xscale("log", base=2)
            ax.set_xticks(
                sorted(all_context_lengths),
                labels=[str(cl) for cl in sorted(all_context_lengths)],
            )
            ax.set_ylabel("Ruler Match Score")
            ax.set_title(format_task_for_title(subtask_name))
            if subtask_name == "average":
                # Visually emphasize the average subplot
                ax.set_facecolor("#f7f7f7")
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor("#888888")
                    spine.set_linewidth(1.5)
                ax.set_title(
                    "RULER" if hide_details else "Overall Performance on RULER",
                    fontsize=12,
                    fontweight="heavy",
                    # fontstyle="italic",
                )
                ax.set_ylabel("Average Ruler Match Score")
            handles, labels = ax.get_legend_handles_labels()
            for handle, label in zip(handles, labels):
                legend_dict[label] = handle
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(0, 1)  # ymax)

        if has_average and n_details > 0:
            # First row: average + legend; remaining rows: detail subtasks
            detail_cols = math.ceil(math.sqrt(n_details))
            cols = max(2, detail_cols) if not separate_legend else max(1, detail_cols)
            detail_rows = math.ceil(n_details / cols)
            rows = 1 + detail_rows
            detail_start = cols
        elif has_average:
            # Only average (hide_details)
            cols = 1 if separate_legend else 2
            rows = 1
            detail_start = cols
        else:
            # Only details, no average
            n_plots = n_details + (0 if separate_legend else 1)
            cols = math.ceil(math.sqrt(n_plots))
            rows = math.ceil(n_plots / cols)
            detail_start = 0

        if rows_cols is not None:
            rows, cols = rows_cols
            n_needed = (
                (1 if has_average else 0) + n_details + (0 if separate_legend else 1)
            )
            assert (
                rows * cols >= n_needed
            ), f"--rows_cols {rows}x{cols} = {rows * cols} subplots, but {n_needed} are needed"
            detail_start = cols if has_average else 0

        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        axes = axes.flatten() if rows * cols > 1 else [axes]
        legend_dict = {}

        if has_average:
            _plot_ruler_on_ax(axes[0], "average")
            # Hide xlabel when detail rows exist below
            if n_details > 0:
                axes[0].set_xlabel("")

        for i, subtask in enumerate(detail_subtasks):
            _plot_ruler_on_ax(axes[detail_start + i], subtask)
            ymax_val = _resolve_ymax(ymax, i)
            if ymax_val is not None:
                axes[detail_start + i].set_ylim(top=ymax_val)

        # Hide xlabel on non-bottom-row detail subplots
        for i in range(n_details):
            if i + cols < n_details:
                axes[detail_start + i].set_xlabel("")

        # Clean up unused axes
        used = set()
        if has_average:
            used.add(0)
        for i in range(n_details):
            used.add(detail_start + i)

        legend_dict = _sort_legend_dict(legend_dict, df)
        if separate_legend:
            legend_fig = plt.figure(figsize=(4, max(2, 0.4 * len(legend_dict))))
            _draw_legend(legend_fig, legend_dict, as_figure=True)
        else:
            legend_idx = 1 if has_average else (rows * cols - 1)
            used.add(legend_idx)
            axes[legend_idx].axis("off")
            _draw_legend(axes[legend_idx], legend_dict)

        for j in range(rows * cols):
            if j not in used:
                fig.delaxes(axes[j])

    else:
        list_of_tasks_to_plot = [
            task
            for task in list_of_tasks_to_plot
            if task[0] in set(df["task"].unique())
        ]
        n_tasks = len(list_of_tasks_to_plot)
        if not isinstance(max_subplot, int) or n_tasks > max_subplot:
            print("Splitting results in different figures...")
            for i, chunk_list in enumerate(
                [
                    list_of_tasks_to_plot[i : i + max_subplot]
                    for i in range(0, n_tasks, max_subplot)
                ]
                if isinstance(max_subplot, int)
                else [
                    list_of_tasks_to_plot[
                        sum(max_subplot[:i]) : sum(max_subplot[: i + 1])
                    ]
                    for i in range(len(max_subplot))
                ]
            ):
                if output_file:
                    base, ext = os.path.splitext(output_file)
                    chunk_output_file = f"{base}_part{i}{ext}"
                else:
                    chunk_output_file = None
                plot_list_of_tasks(
                    df,
                    chunk_list,
                    output_file=chunk_output_file,
                    title=title,
                    xlog=xlog,
                    fit=fit,
                    unit=unit,
                    use_dots=use_dots,
                    apply_phase_style=apply_phase_style,
                    max_tokens=max_tokens,
                    checkpoint_index=checkpoint_index,
                    hide_details=hide_details,
                    dpi=dpi,
                    max_subplot=max_subplot,
                    add_aggregate=add_aggregate,
                    aggregate_tasks=aggregate_tasks,
                    separate_legend=separate_legend,
                    rows_cols=rows_cols,
                    color_list=color_list,
                    linestyle_list=linestyle_list,
                    linewidth_list=linewidth_list,
                    marker_list=marker_list,
                    bar_group_map=bar_group_map,
                    legend_note=legend_note,
                    task_categories=task_categories,
                    alpha_list=alpha_list,
                    suptitle=suptitle,
                    print_numbers=print_numbers,
                    ymax=ymax,
                )
            return

        if hide_details and add_aggregate:
            num_tasks = 0
        else:
            num_tasks = len(list_of_tasks_to_plot)

        color_map = assign_colors(
            df, apply_phase_style=apply_phase_style, color_list=color_list
        )  # Global color map
        style_map = assign_styles(
            df, apply_phase_style=apply_phase_style, linestyle_list=linestyle_list
        )
        linewidth_map = assign_linewidths(df, linewidth_list)
        marker_map = assign_markers(df, marker_list)
        alpha_map = assign_alphas(df, alpha_list)
        logo_map = assign_logos(df, logo_list)

        # Single-point bar comparisons (one bar per model): color models by surname
        # and distinguish same-surname variants with hatches. Skipped for multi-
        # checkpoint curve plots and when colors are set explicitly via --color. Only
        # kicks in when at least two models actually share a surname, so plots without
        # variants keep their previous colors.
        hatch_map = None

        def _selected_len(row):
            # Number of distinct checkpoints each series will show after selection (mirrors
            # select_checkpoint). A single checkpoint evaluated several times still counts
            # as one -- the disagreement becomes side-by-side bars, not a curve.
            tokens = row["tokens"]
            distinct = len(set(tokens)) if hasattr(tokens, "__len__") else 1
            if checkpoint_index is None:
                return distinct
            return (
                1
                if get_checkpoint_index(checkpoint_index, row["expe_name"]) is not None
                else distinct
            )

        bars_mode = len(df) > 0 and df.apply(_selected_len, axis=1).max() == 1
        if hatch_list:
            # An explicit --hatch overrides the automatic variant hatching and applies
            # even when --color is set (hatches only affect bars, never line plots).
            # 'none'/'plain'/'solid' means an unhatched (solid) bar.
            norm_hatches = [
                "" if str(h).lower() in ("none", "plain", "solid") else h
                for h in hatch_list
            ]
            hatch_map = _map_by_order(df, norm_hatches)
        elif bars_mode and color_list is None:
            variant_colors, variant_hatches = assign_variant_colors_and_hatches(df)
            if any(variant_hatches.values()):
                color_map, hatch_map = variant_colors, variant_hatches

        if add_aggregate:
            # Layout: first row for aggregate + legend, remaining rows for details
            if num_tasks > 0:
                detail_cols = math.ceil(math.sqrt(num_tasks))
                cols = (
                    max(2, detail_cols) if not separate_legend else max(1, detail_cols)
                )
                # A wider aggregate (--average_span) needs room on its row for the
                # legends: at least two more columns.
                if average_span > 1:
                    cols = max(cols, average_span + 2)
                detail_rows = math.ceil(num_tasks / cols)
            else:
                cols = 1 if separate_legend else 2
                detail_rows = 0
            rows = 1 + detail_rows
            detail_start = cols
        else:
            # No aggregate: flat layout for details + legend
            num_plots = num_tasks + (0 if separate_legend else 1)
            cols = math.ceil(math.sqrt(num_plots))
            rows = math.ceil(num_plots / cols)
            detail_start = 0

        if rows_cols is not None:
            rows, cols = rows_cols
            n_needed = (
                (1 if add_aggregate else 0) + num_tasks + (0 if separate_legend else 1)
            )
            assert (
                rows * cols >= n_needed
            ), f"--rows_cols {rows}x{cols} = {rows * cols} subplots, but {n_needed} are needed"
            detail_start = cols if add_aggregate else 0

        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        if rows * cols == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        # A wider aggregate subplot (--average_span): it takes the first cells of the
        # first row. A "Model" legend in several columns (see LEGEND_MAX_ROWS) takes
        # as many cells after it. The other cells of the row shift left, the freed
        # cells at the end of the row being None.
        legend_cells = (
            1
            if separate_legend or not add_aggregate
            else math.ceil((df["expe_name"].nunique() + 1) / LEGEND_MAX_ROWS)
        )
        legend_cells = min(legend_cells, cols - 1)
        span = max(1, min(average_span, cols - legend_cells)) if add_aggregate else 1
        if span > 1 or legend_cells > 1:
            gridspec = axes[0].get_gridspec()
            for a in axes[: span + legend_cells]:
                a.remove()
            merged = [fig.add_subplot(gridspec[0, :span])]
            if not separate_legend:
                merged.append(fig.add_subplot(gridspec[0, span : span + legend_cells]))
            free = cols - len(merged) - len(axes[span + legend_cells : cols])
            axes = [
                *merged,
                *axes[span + legend_cells : cols],
                *([None] * free),
                *axes[cols:],
            ]

        legend_dict = {}
        used = set()

        if add_aggregate:
            agg_ax = axes[0]
            used.add(0)
            plot_aggregate(
                agg_ax,
                df,
                aggregate_tasks or list_of_tasks_to_plot,
                color_map=color_map,
                style_map=style_map,
                xlog=xlog,
                unit=unit,
                use_dots=use_dots,
                max_tokens=max_tokens,
                checkpoint_index=checkpoint_index,
                title=title
                if hide_details
                else (f"Overall Performance on {title}" if title else None),
                print_numbers=print_numbers,
                hatch_map=hatch_map,
                linewidth_map=linewidth_map,
                marker_map=marker_map,
                bar_group_map=bar_group_map,
                alpha_map=alpha_map,
                reference_names=reference_names,
                logo_map=logo_map,
            )
            # Visually emphasize the aggregate subplot
            agg_ax.set_facecolor("#f7f7f7")
            for spine in agg_ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#888888")
                spine.set_linewidth(1.5)
            agg_ax.set_title(
                agg_ax.get_title(),
                fontsize=12,
                fontweight="heavy",
                # fontstyle="italic",
            )
            handles, labels = agg_ax.get_legend_handles_labels()
            for handle, label in zip(handles, labels):
                legend_dict[label] = handle
            # Hide xlabel when detail rows exist below
            if num_tasks > 0:
                agg_ax.set_xlabel("")

        repeated_titles = Counter(
            format_task_for_title(task) for task, _ in list_of_tasks_to_plot[:num_tasks]
        )
        for i, (task, metric) in enumerate(list_of_tasks_to_plot[:num_tasks]):
            ax_idx = detail_start + i
            used.add(ax_idx)
            plot_task(
                axes[ax_idx],
                df,
                task,
                metric,
                color_map=color_map,
                style_map=style_map,
                xlog=xlog,
                fit=fit,
                unit=unit,
                use_dots=use_dots,
                max_tokens=max_tokens,
                checkpoint_index=checkpoint_index,
                print_numbers=print_numbers,
                hatch_map=hatch_map,
                linewidth_map=linewidth_map,
                marker_map=marker_map,
                bar_group_map=bar_group_map,
                alpha_map=alpha_map,
                reference_names=reference_names,
                show_rates=show_rates,
            )

            # A benchmark shown in several panels (one per metric): the metric goes in
            # the title, so that the panels can be told apart.
            if repeated_titles[format_task_for_title(task)] > 1:
                axes[ax_idx].set_title(
                    f"{format_task_for_title(task)} ({format_metric_for_title(metric)})"
                )
            # The skill of the benchmark (e.g. "Science: ARC easy"), for the groups that
            # define one (TASK_CATEGORIES).
            if task_categories and task in task_categories:
                axes[ax_idx].set_title(
                    f"{task_categories[task]}: {axes[ax_idx].get_title()}"
                )

            ymax_val = _resolve_ymax(ymax, i)
            if ymax_val is not None:
                axes[ax_idx].set_ylim(top=ymax_val)

            handles, labels = axes[ax_idx].get_legend_handles_labels()
            for handle, label in zip(handles, labels):
                legend_dict[label] = handle

        legend_dict = _sort_legend_dict(legend_dict, df)
        if legend_note:
            legend_dict[legend_note.replace("\\n", "\n")] = Line2D(
                [], [], color="black", linestyle=":", linewidth=1.2
            )
        # The truncation/loop overlay entries get their own legend, next to the "Model"
        # one: in the third cell of the first row (with the aggregate), else in the
        # cell before the "Model" legend, when that cell is free; otherwise both
        # legends are stacked in the same cell (or standalone legend figure).
        model_legend = {k: v for k, v in legend_dict.items() if k not in _RATE_LABELS}
        rate_legend = {k: v for k, v in legend_dict.items() if k in _RATE_LABELS}
        if separate_legend:
            legend_fig = plt.figure(
                figsize=(4, max(2, 0.4 * (len(legend_dict) + 2 * bool(rate_legend))))
            )
            if rate_legend:
                _stack_legends(legend_fig, model_legend, rate_legend, as_figure=True)
            else:
                _draw_legend(legend_fig, model_legend, as_figure=True)
        else:
            legend_idx = 1 if add_aggregate else (rows * cols - 1)
            used.add(legend_idx)
            axes[legend_idx].axis("off")
            rate_idx = (
                (2 if cols >= span + legend_cells + 1 else None)
                if add_aggregate
                else (rows * cols - 2 if rows * cols >= 2 else None)
            )
            if rate_legend and rate_idx is not None and rate_idx not in used:
                _draw_legend(axes[legend_idx], model_legend)
                used.add(rate_idx)
                axes[rate_idx].axis("off")
                _draw_legend(axes[rate_idx], rate_legend, title=_RATE_LEGEND_TITLE)
            elif rate_legend:
                _stack_legends(axes[legend_idx], model_legend, rate_legend)
            else:
                _draw_legend(axes[legend_idx], model_legend)

        # Remove unused axes
        for j in range(rows * cols):
            if j not in used and axes[j] is not None:
                fig.delaxes(axes[j])

        # Hide xlabel on non-bottom-row detail subplots
        for i in range(num_tasks):
            if i + cols < num_tasks:
                axes[detail_start + i].set_xlabel("")

        if title and not add_aggregate and not suptitle:
            fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

    if suptitle:
        fig.suptitle(suptitle, fontsize=16, fontweight="bold", y=1.02)

    fig.tight_layout(h_pad=1.5, w_pad=1.5)
    if output_file:
        _save_figure(fig, output_file, dpi)
        print(f"Saved figure to {output_file}")

    # Save or show the separate legend figure if it exists
    if legend_fig is not None:
        if output_file:
            base, ext = os.path.splitext(output_file)
            legend_file = f"{base}_legend{ext}"
            _save_figure(legend_fig, legend_file, dpi)
            print(f"Saved legend to {legend_file}")
            plt.close(legend_fig)


def check_all_systems_have_results(
    df, list_of_tasks_to_plot, group_name, ignore_no_results=False
):
    """Raise if any system (expe_name) has no result among the tasks to plot.

    With ignore_no_results=True, warn instead of raising.
    """
    task_metric_pairs = set(list_of_tasks_to_plot)
    plotted_systems = set()
    for _, row in df.iterrows():
        if (row["task"], row["metric"]) not in task_metric_pairs:
            continue
        score = row["score"]
        has_data = (
            len(score) > 0
            if isinstance(score, (list, tuple, np.ndarray))
            else score is not None
        )
        if has_data:
            plotted_systems.add(row["expe_name"])
    missing = sorted(set(df["expe_name"].unique()) - plotted_systems)
    if missing:
        message = (
            f"No results to plot for group '{group_name}' for the following "
            f"system(s): {', '.join(missing)}."
        )
        if ignore_no_results:
            print(f"WARNING: {message}")
        else:
            raise RuntimeError(message)


def overall_average_scores(df, groups, checkpoint_index=None):
    """Mean over ``groups`` of each system's average normalized score in the group.

    The average of a group is the one of plot_aggregate without the EuroEval rank score:
    the mean of the scores normalized between the random baseline and 1, at the selected
    checkpoint (the last one by default), BLEU-like metrics excluded. A system missing a
    benchmark of a group gets no score (None).
    """
    group_scores = {name: [] for name in df["expe_name"].unique()}
    for g in groups:
        if g in ("all", "agg"):
            continue
        tasks = [
            (t, m)
            for t, m in resolve_aggregate(g)
            if m not in ("bleu", "bleu_4", "metricx")
        ]
        # system -> (task, metric) -> scores (a benchmark can have several rows)
        per_system = {name: {} for name in group_scores}
        for task, metric in tasks:
            random_baseline = chance_level("|".join(task.split("|")[:-1]), metric)
            df_task = df[(df["task"] == task) & (df["metric"] == metric)]
            for _, row in df_task.iterrows():
                tokens = (
                    row["tokens"]
                    if isinstance(row["tokens"], list)
                    else [row["tokens"]]
                )
                scores = (
                    row["score"] if isinstance(row["score"], list) else [row["score"]]
                )
                index = get_checkpoint_index(checkpoint_index, row["expe_name"])
                chosen = sorted(set(tokens))[-1 if index is None else index]
                score = float(
                    np.mean([x for t, x in zip(tokens, scores) if t == chosen])
                )
                # A score below 0 (e.g. a negative MCC) normalizes to 0, as below random.
                per_system[row["expe_name"]].setdefault((task, metric), []).append(
                    normalize_within_range(
                        max(score, min(0.0, random_baseline)), random_baseline, 1.0
                    )
                )
        for name, values in per_system.items():
            group_scores[name].append(
                float(np.mean([np.mean(v) for v in values.values()]))
                if len(values) == len(tasks)
                else None
            )
    return {
        name: (None if None in values or not values else float(np.mean(values)))
        for name, values in group_scores.items()
    }


def sort_systems_by_average(df, args):
    """Sort the systems after the first ``args.sort_by_average`` ones by increasing
    overall average score (see overall_average_scores), keeping their styles.

    The score is averaged over the groups of ``args.sort_on`` (default: the plotted
    groups). With ``--bar_group``, the systems are sorted within their bar group.

    Systems without a score (missing benchmarks) are put last. The per-system style
    lists (--color, --alpha, ...) are reordered the same way.
    """
    names = list(df["expe_name"].unique())
    kept = names[: args.sort_by_average]
    sort_groups = args.sort_on or args.group
    if args.sort_on:
        print(f"Sorting on the groups {' '.join(sort_groups)}")
    scores = overall_average_scores(df, sort_groups, args.checkpoint_index)
    rest = names[args.sort_by_average :]
    # With --bar_group, the systems are sorted within their group (groups in the order
    # of their first system on the command line).
    bar_group = getattr(args, "bar_group_map", None) or {}
    group_rank = {}
    for name in names:
        group_rank.setdefault(bar_group.get(name), len(group_rank))
    unscored = [name for name in rest if scores[name] is None]
    if unscored:
        print(f"WARNING: no overall average for {unscored}: put last.")
    order = (
        kept
        + sorted(
            (name for name in rest if scores[name] is not None),
            key=lambda n: (group_rank[bar_group.get(n)], scores[n]),
        )
        + unscored
    )
    for name in order:
        if scores[name] is not None:
            print(f"Overall average: {scores[name]:.2f} {name}")
    position = {name: i for i, name in enumerate(names)}
    for option in (
        "color",
        "alpha",
        "hatch",
        "logo",
        "linestyle",
        "linewidth",
        "marker",
    ):
        spec = getattr(args, option, None)
        if spec:
            items = spec.split()
            items = [items[i % len(items)] for i in range(len(names))]
            setattr(args, option, " ".join(items[position[name]] for name in order))
    df = df.assign(
        _order=df["expe_name"].map({name: i for i, name in enumerate(order)})
    )
    return (
        df.sort_values("_order", kind="stable")
        .drop(columns="_order")
        .reset_index(drop=True)
    )


def plot_experiments(df, args, max_subplot=20, task_list_map=None):
    if args.output_path:
        os.makedirs(args.output_path, exist_ok=True)

    for g in args.group:
        print(f"Processing group: {g}...")
        if args.plot_time:
            # Time mode: one plot per *list* of benchmarks (df already holds one
            # series per eval list, with metric "time"). The group selects which
            # benchmarks matter; every eval list containing one of them is plotted.
            if g == "agg":
                print(
                    "WARNING: group 'agg' is not supported with --plot_time; skipping."
                )
                continue
            if g == "all":
                target_lists = sorted(df["task"].drop_duplicates())
            else:
                group_tasks = {task for task, _metric in resolve_group(g)}
                target_lists = sorted(
                    {
                        eval_list
                        for task in group_tasks
                        for eval_list in (task_list_map or {}).get(task, ())
                    }
                )
            if not target_lists:
                message = f"No evaluation-time results to plot for group '{g}'."
                if args.ignore_no_results:
                    print(f"WARNING: {message}")
                    continue
                raise RuntimeError(message)
            list_of_tasks_to_plot = [(eval_list, "time") for eval_list in target_lists]
            add_aggregate = False
        else:
            if g == "all":
                list_of_tasks_to_plot = list(
                    df[["task", "metric"]]
                    .drop_duplicates()
                    .itertuples(index=False, name=None)
                )
                list_of_tasks_to_plot = [
                    task
                    for task in list_of_tasks_to_plot
                    if (task[0] != "all")
                    and not ("mmlu" in task[0] and "average" not in task[0])
                ]
            elif g == "agg":
                # Take all the row that have metric == "agg"
                list_of_tasks_to_plot = list(
                    df[df["metric"] == "agg"][["task", "metric"]]
                    .drop_duplicates()
                    .itertuples(index=False, name=None)
                )
            else:
                list_of_tasks_to_plot = resolve_group(g)

            check_all_systems_have_results(
                df, list_of_tasks_to_plot, g, ignore_no_results=args.ignore_no_results
            )

            # Skip the aggregate/average subplot when there is a single benchmark:
            # the average would be identical to that benchmark's own plot.
            add_aggregate = (
                g not in ("all", "agg")
                and not args.hide_average
                and len(list_of_tasks_to_plot) > 1
            )
        aggregate_tasks = (
            resolve_aggregate(g)
            if add_aggregate and g.partition("/")[0] in aggregate_group_mapping
            else None
        )
        info_str = f"{'_xlog' if args.xlog else ''}{'_fit' if args.fit else ''}{'_flops' if args.unit == 'FLOPs' else ''}"
        info_str += "_average" if (args.hide_details and add_aggregate) else "_details"
        if args.plot_time:
            info_str += "_time"
        g_for_filename = g.replace("/", "_")
        filename = f"{args.filename_prefix}{g_for_filename}{info_str}{args.filename_suffix}.{args.format}"

        output_file = (
            os.path.join(args.output_path, filename) if args.output_path else None
        )
        plot_list_of_tasks(
            df,
            list_of_tasks_to_plot,
            output_file,
            xlog=args.xlog,
            fit=args.fit,
            unit=args.unit,
            use_dots=args.use_dots,
            max_tokens=args.max_tokens,
            max_subplot=max_subplot,
            apply_phase_style=args.apply_phase_style,
            checkpoint_index=args.checkpoint_index,
            hide_details=args.hide_details,
            dpi=args.dpi,
            add_aggregate=add_aggregate,
            separate_legend=args.separate_legend,
            # With --group_title the group name becomes the global figure title; the
            # aggregate subplot then keeps a plain "Overall Performance" (title=None).
            title=None if args.group_title else format_group_name_for_title(g),
            rows_cols=args.rows_cols
            or (
                GROUP_ROWS_COLS.get(g.partition("/")[0])
                if add_aggregate and not args.hide_details
                else None
            ),
            color_list=parse_style_list(args.color),
            linestyle_list=parse_style_list(args.linestyle),
            linewidth_list=parse_style_list(args.linewidth, cast=float),
            marker_list=parse_style_list(args.marker),
            bar_group_map=getattr(args, "bar_group_map", None),
            legend_note=args.legend_note,
            task_categories=TASK_CATEGORIES.get(g.partition("/")[0]),
            alpha_list=parse_style_list(args.alpha, cast=float),
            hatch_list=parse_style_list(args.hatch),
            logo_list=parse_style_list(args.logo),
            average_span=args.average_span,
            reference_names=getattr(args, "reference_names", None),
            show_rates=not args.hide_rates,
            aggregate_tasks=aggregate_tasks,
            suptitle=(format_group_name_for_title(g) or g)
            if args.group_title
            else args.title,
            print_numbers=args.print_numbers,
            ymax=args.ymax,
        )

    if not args.output_path:
        plt.show()


def process_experiments(args):
    # Read and aggregate all results
    all_results = []

    if args.legend:
        assert len(args.legend) <= len(
            args.experiment_path
        ), "Length of legend must match number of experiment paths."
        args.legend = [legend.replace("_", " ") for legend in args.legend]
        if len(args.legend) < len(args.experiment_path):
            args.legend += [None] * (len(args.experiment_path) - len(args.legend))

    args.exclude_tasks_map = {}
    for spec in args.exclude_tasks:
        index, _, regex = spec.partition(":")
        assert (
            index.isdigit() and regex
        ), f"--exclude_tasks: expected INDEX:REGEX, got {spec}"
        args.exclude_tasks_map.setdefault(int(index), []).append(regex)

    benchmarks_per_tasktype_ref = None
    missing_systems = []
    for iexpe, path in enumerate(args.experiment_path):
        # Step 1: read experiment results
        expe_name = args.legend[iexpe] if args.legend else None
        df = read_experiment_results(
            path,
            evaluation_dir=args.evaluation_dir,
            expe_name=expe_name,
            checkpoint_index=args.checkpoint_index,
        )

        if df is None or df.empty:
            missing_systems.append(expe_name if expe_name else path)
            continue
        for regex in args.exclude_tasks_map.get(iexpe, []):
            df = df[~df["task"].str.contains(regex, regex=True)]

        # Step 2: calculate aggregated scores if needed
        if "agg" in args.group:
            benchmarks_per_tasktype, df_agg = calculate_agg_score(
                df, check_aggregation=args.check_aggregation
            )
            df_agg = df_agg.dropna()

            # Check that the benchmarks per task type are the same across experiments
            # (otherwise, the aggregated scores are not comparable)
            if benchmarks_per_tasktype_ref is None:
                benchmarks_per_tasktype_ref = benchmarks_per_tasktype
                ref_name = expe_name if expe_name else path
            else:
                check_benchmarks_by_tasktype(
                    benchmarks_per_tasktype_ref,
                    benchmarks_per_tasktype,
                    ref_name,
                    expe_name if expe_name else path,
                )

            df = pd.concat([df, df_agg])

        # Step 3: process the results
        df = process_results(df, fit=args.fit, window=args.window)

        # Step 4: collect results
        all_results.append(df)

    if missing_systems:
        message = "No results found for the following system(s): " + ", ".join(
            missing_systems
        )
        if args.ignore_no_results:
            print(f"WARNING: {message}")
        else:
            raise RuntimeError(message)

    # Combine all results into a single DataFrame
    final_df = pd.concat(all_results, ignore_index=True)
    if final_df.empty:
        print("No results found for the given experiments.")
        exit(0)

    if benchmarks_per_tasktype_ref is not None:
        print("===== AGGREGATED BENCHMARKS PER TASK TYPE =====")
        for (task_type, language), benchmarks in sorted(
            benchmarks_per_tasktype_ref.items()
        ):
            print(f"[{task_type} / {language}]")
            for benchmark in sorted(benchmarks):
                print(f"  - {format_task_for_title(benchmark)}")
            print()

    return final_df


def process_experiments_time(args):
    """Read experiments and build a per-list total-evaluation-time dataframe.

    The evaluation time is stored once per results file (i.e. once per *list* of
    benchmarks, not per benchmark), so the returned dataframe has one series per
    eval list: same "curve" shape as :func:`process_experiments` but with
    ``task`` = the eval list, ``metric`` = ``"time"`` and ``score`` = the total
    evaluation time in seconds.

    Returns ``(time_df, task_list_map)`` where ``task_list_map`` maps each
    benchmark task name to the set of eval lists it was found in, used to turn a
    ``--group`` (a set of benchmarks) into the eval lists to plot.
    """
    if args.legend:
        assert len(args.legend) <= len(
            args.experiment_path
        ), "Length of legend must match number of experiment paths."
        args.legend = [legend.replace("_", " ") for legend in args.legend]
        if len(args.legend) < len(args.experiment_path):
            args.legend += [None] * (len(args.experiment_path) - len(args.legend))

    # Process each experiment separately and concatenate in command-line order, so
    # the experiment order is preserved (same as process_experiments) -- otherwise a
    # single global groupby would sort the systems alphabetically.
    time_results = []
    task_list_map = {}
    missing_systems = []
    for iexpe, path in enumerate(args.experiment_path):
        expe_name = args.legend[iexpe] if args.legend else None
        df = read_experiment_results(
            path, evaluation_dir=args.evaluation_dir, expe_name=expe_name
        )
        if df is None or df.empty:
            missing_systems.append(expe_name if expe_name else path)
            continue
        if "eval_list" not in df.columns or "eval_time" not in df.columns:
            continue

        # benchmark task name -> eval list(s) it appears in
        for task, eval_list in (
            df[["task", "eval_list"]].dropna().itertuples(index=False, name=None)
        ):
            task_list_map.setdefault(task, set()).add(eval_list)

        # One time value per results file (= per eval list per checkpoint).
        raw = df.dropna(subset=["eval_time", "eval_list"]).drop_duplicates(
            subset=["eval_list", "expe_name", "tokens", "timestamp"]
        )
        if raw.empty:
            continue
        time_rows = pd.DataFrame(
            {
                "task": raw["eval_list"].to_numpy(),
                "max_samples": raw["max_samples"].to_numpy(),
                "metric": "time",
                "expe_name": raw["expe_name"].to_numpy(),
                "tokens": raw["tokens"].to_numpy(),
                "FLOPs": raw["FLOPs"].to_numpy(),
                "score": raw["eval_time"].to_numpy(),
                "stderr": np.nan,
                "model_size": raw["model_size"].to_numpy(),
                "timestamp": raw["timestamp"].to_numpy(),
            }
        )
        time_results.append(
            process_results(time_rows, window=args.window, fit=args.fit)
        )

    if missing_systems:
        message = "No results found for the following system(s): " + ", ".join(
            missing_systems
        )
        if args.ignore_no_results:
            print(f"WARNING: {message}")
        else:
            raise RuntimeError(message)

    if not time_results:
        print("No evaluation-time results found for the given experiments.")
        exit(0)

    time_df = pd.concat(time_results, ignore_index=True)
    return time_df, task_list_map


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment_path",
        type=str,
        nargs="+",
        help="List of all the experiments you want to plot",
    )
    parser.add_argument(
        "--group",
        type=str,
        nargs="+",
        default=["all"],
        help="List of predefined groups of tasks you want to plot (you can add "
        "groups in the mapping if you want), plus the special groups 'all' and "
        "'agg'. A group can be restricted to a subset of its tasks with the "
        "'group/regex' syntax: e.g. 'finetune/mixeval' keeps only the tasks of "
        "the 'finetune' group whose name matches the regex 'mixeval'. "
        f"Available groups: {', '.join(['all', 'agg'] + list(task_group_mapping.keys()))}. "
        f"Aliases (expand to several groups): {', '.join(k + ' -> ' + ' '.join(v) for k, v in group_aliases.items())}.",
    )
    parser.add_argument(
        "--ignore-no-results",
        dest="ignore_no_results",
        action="store_true",
        help="Do not raise an exception when a system has no results to plot; "
        "warn and skip it instead.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Global title (suptitle) added at the top of each figure.",
    )
    parser.add_argument(
        "--group_title",
        action="store_true",
        help="Use the benchmark group's name as the global figure title, e.g. "
        "'--group instruct' titles each figure 'English', 'French', 'Math', 'RAG', "
        "'Safety'. Overrides --title.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Output path where your plot are storred",
    )
    parser.add_argument(
        "--filename_prefix",
        type=str,
        default="",
        help="Prefix for the output filename.",
    )
    parser.add_argument(
        "--filename_suffix",
        type=str,
        default="",
        help="Suffix for the output filename.",
    )
    parser.add_argument(
        "--evaluation_dir",
        type=str,
        default="evaluation",
    )
    parser.add_argument("--xlog", action="store_true", help="Use log scale for x-axis")
    parser.add_argument("--fit", action="store_true", help="Fit a linear regression")
    parser.add_argument(
        "--unit",
        choices=["B_tokens", "T_tokens", "FLOPs"],
        default="T_tokens",
        help="Unit for x-axis.",
    )
    parser.add_argument(
        "--use_dots",
        action="store_true",
        help="Use dots to represent data points when there is only one point for the curve (otherwise, a horizontal line will be used)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=1,
        help="Use a sliding window to smooth the curves. 1 means no smoothing.",
    )
    parser.add_argument(
        "--max_tokens", type=int, default=None, help="Max tokens to plot (in B)"
    )
    parser.add_argument("--apply_phase_style", action="store_true")
    parser.add_argument(
        "--checkpoint_index",
        type=str,
        default=None,
        help="If set, only show the specified checkpoint index (ex: 0, -1).",
    )
    parser.add_argument(
        "--legend",
        type=str,
        nargs="*",
        default=[],
        help="List of experiment names to include in the legend.",
    )
    parser.add_argument(
        "--exclude_tasks",
        nargs="+",
        default=[],
        metavar="INDEX:REGEX",
        help="Ignore the results of the INDEX-th system (0-based) on the tasks matching REGEX, "
        "e.g. 2:ruler_(?:65536|131072) for a model whose context window is 32k tokens.",
    )
    parser.add_argument(
        "--hide_details",
        default=False,
        action="store_true",
        help="If set, hide detailed sub-benchmark plots and show only averages/aggregates.",
    )
    parser.add_argument(
        "--hide_average",
        default=False,
        action="store_true",
        help="If set, hide the average/aggregate subplot and show only individual benchmarks.",
    )
    parser.add_argument(
        "--check_aggregation",
        default=False,
        action="store_true",
        help="If set, check that the aggregated benchmarks are the same for all the models (--group agg).",
    )
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument(
        "--format",
        default="png",
        help="File format of the saved figures (e.g. png, pdf).",
    )
    parser.add_argument(
        "--separate_legend",
        default=False,
        action="store_true",
        help="If set, save the legend as a separate figure instead of a subplot.",
    )
    parser.add_argument(
        "--rows_cols",
        type=str,
        default=None,
        help="Enforce subplot grid as ROWSxCOLS (e.g. 3x4). Fails if not enough subplots.",
    )
    parser.add_argument(
        "--color",
        type=str,
        default=None,
        help=(
            "Whitespace-separated list of matplotlib colors, one per system in input "
            "order (cycled if fewer than systems). Any matplotlib color works: single "
            "chars, names or hex. Applies to both bars and lines. "
            "Examples: --color 'r b g' or --color 'cornsilk gold black'."
        ),
    )
    parser.add_argument(
        "--linestyle",
        type=str,
        default=None,
        help=(
            "Whitespace-separated list of line styles, one per system (cycled). Applies "
            "to line plots only (e.g. RULER), not bars. Example: --linestyle '- - -- :'."
        ),
    )
    parser.add_argument(
        "--linewidth",
        type=str,
        default=None,
        help=(
            "Whitespace-separated list of line widths, one per system (cycled). Applies "
            "to line plots only (e.g. RULER), not bars. Example: --linewidth '1 2 3 1 1 2'."
        ),
    )
    parser.add_argument(
        "--marker",
        type=str,
        default=None,
        help=(
            "Whitespace-separated list of matplotlib markers, one per system (cycled), "
            "marking the level of each system (its final checkpoint) on curve plots "
            "instead of the default star; 'none' keeps the star. The markers are also "
            "shown in the legend, and the horizontal line of a single-checkpoint system "
            "then takes its --linestyle ('-' stays dashed), so that the systems can be "
            "told apart in black and white. Example: --marker 'none s ^ D v P X p'."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=str,
        default=None,
        help=(
            "Whitespace-separated list of opacities in [0,1], one per system (cycled). "
            "Applies to both bars and lines. Handy to shade same-colored models by size "
            "(a dark base color + lower alpha = lighter). Example: --alpha '1 0.6 0.35'."
        ),
    )
    parser.add_argument(
        "--hatch",
        type=str,
        default=None,
        help=(
            "Whitespace-separated list of hatch patterns, one per system (cycled). "
            "Applies to bars only (ignored on line plots). Overrides the automatic "
            "variant hatching and works even together with --color. Patterns are "
            "matplotlib hatches: / \\ | - + x o O . * ; repeat a character for a denser "
            "fill (e.g. '///'); use 'none' (or 'plain') for a solid, unhatched bar. "
            "Example: --hatch 'none /// ... xxx'."
        ),
    )
    parser.add_argument(
        "--logo",
        type=str,
        default=None,
        help=(
            "Whitespace-separated list of logo image paths, one per system (cycled), "
            "drawn above each bar of the aggregate (average) plot; 'none' for no logo. "
            "Paths must not contain spaces. Example: --logo 'luciole.png none qwen.png'."
        ),
    )
    parser.add_argument(
        "--reference",
        type=int,
        nargs="+",
        default=None,
        metavar="INDEX",
        help=(
            "Indices (from 0, in command-line order) of reference systems: a dashed line "
            "of their color marks the level of their bar in every bar plot. "
            "Example: --reference 0 1."
        ),
    )
    parser.add_argument(
        "--sort_by_average",
        type=int,
        default=None,
        metavar="K",
        help=(
            "Keep the first K systems in command-line order and sort the others by "
            "increasing overall score: the mean, over the plotted groups, of the average "
            "normalized score of each group (no EuroEval rank score)."
        ),
    )
    parser.add_argument(
        "--sort_on",
        nargs="+",
        default=None,
        metavar="GROUP",
        help=(
            "With --sort_by_average: the groups whose average normalized scores are "
            "averaged to sort the systems (default: the plotted groups). Example: "
            "--sort_on instruct_en instruct_fr."
        ),
    )
    parser.add_argument(
        "--bar_group",
        type=int,
        nargs="+",
        default=None,
        metavar="N",
        help=(
            "One group number per system (in command-line order), e.g. to set apart "
            "models of a bigger size: in bar plots, the bars of different groups are "
            "separated by a gap and a vertical dotted line, and --sort_by_average sorts "
            "the systems within their group. Example: --bar_group 0 0 0 1 1."
        ),
    )
    parser.add_argument(
        "--legend_note",
        type=str,
        default=None,
        help=(
            "Text of an extra legend entry with a dotted black line, e.g. to explain the "
            "separation of --bar_group ('\\n' for a line break)."
        ),
    )
    parser.add_argument(
        "--average_span",
        type=int,
        default=1,
        help=(
            "Number of subplot cells (of the first row) taken by the aggregate (average) "
            "subplot, to make it wider (e.g. 2 for room for the logos of --logo)."
        ),
    )
    parser.add_argument(
        "--hide_rates",
        action="store_true",
        help=(
            "Do not overlay the truncation/loop rates (thinking_truncation_rate, "
            "truncation_rate, thinking_loop_rate, loop_rate) on bar plots. By default, "
            "when a benchmark logs them (and its scores are in [0, 1]), they are drawn "
            "in two columns over each bar (green: thinking, left; red: answer, right), "
            "the loop rate (dark) nested in the truncation rate (light). They hang from "
            "100%% down by the rate for a higher-is-better score (overlapping the bar "
            "when the rate exceeds 100%% - score), and rise from 0%% for an error rate "
            "(e.g. *failure_rate, abstention_rate)."
        ),
    )
    parser.add_argument(
        "--print_numbers",
        action="store_true",
        help="Print the performance value as text above each bar / data point.",
    )
    parser.add_argument(
        "--ymax",
        type=float,
        nargs="+",
        default=None,
        help="Maximum y-axis value for the individual benchmark plots (not the "
        "'Overall Performance' one). A single value applies to all plots; a list "
        "applies one value per plot, the last value being repeated if there are "
        "fewer values than plots.",
    )
    parser.add_argument(
        "--save_csv",
        action="store_true",
        help="If set, save the processed results to a CSV file instead of plotting.",
    )
    parser.add_argument(
        "--plot_time",
        action="store_true",
        help="Plot the total evaluation time (in seconds) of each list of "
        "benchmarks instead of the performance. Time is measured per results file "
        "(a whole list of benchmarks), so there is one plot per list, not per "
        "benchmark. --group still selects which benchmarks to consider: every list "
        "that contains at least one of them is plotted (including the other "
        "benchmarks that were run together in the same list).",
    )

    args = parser.parse_args()

    # Expand group aliases (e.g. "instruct" -> its constituent groups), so that passing
    # an alias is equivalent to passing its groups on the command line (one plot each).
    # Order is preserved and duplicates removed (an alias may overlap another --group).
    expanded_groups = []
    for g in args.group:
        for expanded in group_aliases.get(g, [g]):
            if expanded not in expanded_groups:
                expanded_groups.append(expanded)
    args.group = expanded_groups

    # Validate group specs early (resolve_group raises on unknown group / bad regex)
    for g in args.group:
        if g not in ("all", "agg"):
            resolve_group(g)

    if args.rows_cols is not None:
        parts = args.rows_cols.split("x")
        assert (
            len(parts) == 2
        ), f"--rows_cols must be in ROWSxCOLS format (e.g. 3x4), got '{args.rows_cols}'"
        args.rows_cols = (int(parts[0]), int(parts[1]))

    if args.plot_time:
        df, task_list_map = process_experiments_time(args)
        print(df)
        plot_experiments(df, args, max_subplot=20, task_list_map=task_list_map)
        exit(0)

    df = process_experiments(args)
    # The references are given by command-line position: resolve them to names before
    # any reordering (--sort_by_average).
    if args.reference:
        num = len(args.experiment_path)
        bad = [i for i in args.reference if not -num <= i < num]
        assert not bad, f"--reference {bad}: only {num} systems"
        args.reference_names = set()
        for i in args.reference:
            name = (args.legend[i] if args.legend else None) or os.path.basename(
                os.path.normpath(args.experiment_path[i])
            )
            if name in set(df["expe_name"]):
                args.reference_names.add(name)
            else:
                print(f"WARNING: reference system {i} ({name}) has no results")
    if args.bar_group:
        num = len(args.experiment_path)
        assert (
            len(args.bar_group) == num
        ), f"--bar_group: {len(args.bar_group)} values for {num} systems"
        args.bar_group_map = {}
        for i, group in enumerate(args.bar_group):
            name = (
                args.legend[i] if args.legend and i < len(args.legend) else None
            ) or (os.path.basename(os.path.normpath(args.experiment_path[i])))
            args.bar_group_map[name] = group
    if args.sort_by_average is not None:
        df = sort_systems_by_average(df, args)
    print(df)

    if args.save_csv:
        if args.group != ["all"]:
            list_of_tasks_to_plot = [
                task
                for g in args.group
                if g not in ("all", "agg")
                for task in resolve_group(g)
            ]
            mask = (
                df[["task", "metric"]].apply(tuple, axis=1).isin(list_of_tasks_to_plot)
            )
            df = df[mask]
        df["score"] = df["score"].apply(lambda x: x[-1] if isinstance(x, list) else x)
        df["stderr"] = df["stderr"].apply(lambda x: x[-1] if isinstance(x, list) else x)
        df["FLOPs"] = df["FLOPs"].apply(lambda x: x[-1] if isinstance(x, list) else x)
        df["tokens"] = df["tokens"].apply(lambda x: x[-1] if isinstance(x, list) else x)
        df.to_csv(os.path.join(args.output_path, "results.csv"), index=False)

    else:
        plot_experiments(df, args, max_subplot=20)
