"""Export 5 cohesive 16:9 dark-mode BI figures (1920x1080) and a clean interactive
Folium map of the actual top 20 properties in King County, WA.

Writes PNGs into outputs/figures/ and the interactive map into outputs/maps/.
"""

from pathlib import Path

import folium
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy import stats

# Paths
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "kc_house_data.csv"
FIG_DIR = ROOT / "outputs" / "figures"
MAP_DIR = ROOT / "outputs" / "maps"
FIG_DIR.mkdir(parents=True, exist_ok=True)
MAP_DIR.mkdir(parents=True, exist_ok=True)

# Unified dark-mode BI palette (matches milosmirkovic.dev)
BG_FIG = "#0b1120"      # Deep navy canvas
BG_AX = "#111827"       # Elevated slate plot surface
GRID = "#1e293b"        # Subtle border / gridline
TEXT_PRI = "#f8fafc"    # Crisp white headings
TEXT_SEC = "#94a3b8"    # Muted slate axis/subtitle text
TEXT_DIM = "#64748b"    # Footnotes

BLUE = "#3b82f6"        # Primary electric blue
SKY = "#38bdf8"         # Highlight cyan/sky (waterfront)
EMERALD = "#10b981"     # Secondary emerald green (affordable / renovated)
CORAL = "#f43f5e"       # Rose/coral alert accent (expensive)
AMBER = "#f59e0b"       # Amber accent (non-waterfront / median)
SLATE_BAR = "#475569"   # Neutral slate bar

plt.rcParams.update({
    "figure.figsize": (12.8, 7.2),
    "figure.dpi": 150,
    "figure.facecolor": BG_FIG,
    "axes.facecolor": BG_AX,
    "axes.edgecolor": GRID,
    "axes.linewidth": 1.0,
    "axes.labelcolor": TEXT_SEC,
    "axes.titlecolor": TEXT_PRI,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linestyle": "-",
    "grid.linewidth": 0.8,
    "grid.alpha": 0.9,
    "xtick.color": TEXT_SEC,
    "ytick.color": TEXT_SEC,
    "text.color": TEXT_PRI,
    "legend.facecolor": "#0f172a",
    "legend.edgecolor": GRID,
    "legend.labelcolor": TEXT_PRI,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
})

fmt_usd_k = FuncFormatter(lambda x, _: f"${x / 1e3:,.0f}k" if x < 1e6 else f"${x / 1e6:.2f}M")
fmt_usd_short = FuncFormatter(lambda x, _: f"${x / 1e6:.1f}M" if x >= 1e6 else (f"${x / 1e3:.0f}k" if x > 0 else "$0"))
fmt_ppsf = FuncFormatter(lambda x, _: f"${x:,.0f}")


def style_axes(ax, grid_axis="y"):
    ax.set_facecolor(BG_AX)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="-", linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)


def add_header_footer(fig, title, subtitle):
    fig.text(0.05, 0.935, title, fontsize=16.5, fontweight="bold", color=TEXT_PRI, ha="left", va="top", parse_math=False)
    fig.text(0.05, 0.888, subtitle, fontsize=10.5, color=TEXT_SEC, ha="left", va="top", parse_math=False)
    fig.text(
        0.05, 0.022,
        "Source: King County House Sales (Kaggle, May 2014 - May 2015)  |  n = 21,596 cleaned sales (17 data-entry anomalies removed)",
        fontsize=8.5, color=TEXT_DIM, ha="left", va="bottom", parse_math=False,
    )
    fig.text(
        0.95, 0.022,
        "milosmirkovic.dev",
        fontsize=8.5, color=SKY, fontweight="bold", ha="right", va="bottom", alpha=0.85, parse_math=False,
    )


def load_clean_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    # Remove 17 data-entry anomalies: bedrooms == 33 typo (1 row) and bedrooms == 0 / bathrooms == 0 (16 rows)
    clean = df[(df["bedrooms"] > 0) & (df["bedrooms"] < 33) & (df["bathrooms"] > 0)].copy()
    clean["price_per_sqft"] = clean["price"] / clean["sqft_living"]
    clean["is_renovated"] = (clean["yr_renovated"] > 0).astype(int)
    clean["decade"] = (clean["yr_built"] // 10) * 10
    clean["date_dt"] = pd.to_datetime(clean["date"])
    return clean


def plot_01_waterfront_premium(df: pd.DataFrame):
    wf = df[df["waterfront"] == 1]
    nwf = df[df["waterfront"] == 0]

    p_price = stats.mannwhitneyu(wf["price"], nwf["price"], alternative="two-sided").pvalue
    p_ppsf = stats.mannwhitneyu(wf["price_per_sqft"], nwf["price_per_sqft"], alternative="two-sided").pvalue

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2))
    fig.subplots_adjust(left=0.075, right=0.95, top=0.79, bottom=0.13, wspace=0.25)

    # Panel 1: Median vs Mean Price Comparison
    style_axes(ax1, grid_axis="y")
    categories = ["Median Price", "Mean Price"]
    wf_vals = [wf["price"].median(), wf["price"].mean()]
    nwf_vals = [nwf["price"].median(), nwf["price"].mean()]
    x = np.arange(len(categories))
    w = 0.34

    b1 = ax1.bar(x - w / 2, wf_vals, width=w, color=SKY, label=f"Waterfront (n={len(wf)})", zorder=3)
    b2 = ax1.bar(x + w / 2, nwf_vals, width=w, color=AMBER, label=f"Non-Waterfront (n={len(nwf):,})", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            lbl = f"${h / 1e6:.2f}M" if h >= 1e6 else f"${h / 1e3:,.0f}k"
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 38000, lbl, ha="center", va="bottom",
                     fontsize=9.5, fontweight="bold", color=TEXT_PRI)

    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=10.5, fontweight="bold")
    ax1.yaxis.set_major_formatter(fmt_usd_short)
    ax1.set_ylim(0, 2_200_000)
    ax1.set_ylabel("Sale Price (USD)")
    ax1.set_title("Overall Sale Price: Median vs. Mean", fontsize=12, pad=12)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)

    ax1.text(
        0.31, 0.86,
        f"3.11x Median Premium\nMann-Whitney U p = {p_price:.1e}\nWF Living: 2,850 vs 1,910 sqft (+49%)",
        transform=ax1.transAxes, ha="center", va="center", fontsize=8.4, color=TEXT_PRI, parse_math=False,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0f172a", edgecolor=SKY, alpha=0.95),
    )

    # Panel 2: Median Price per Sqft by Bedroom Count (1-6 BR)
    style_axes(ax2, grid_axis="y")
    br_range = [1, 2, 3, 4, 5, 6]
    wf_br = wf[wf["bedrooms"].isin(br_range)].groupby("bedrooms")["price_per_sqft"].median().reindex(br_range)
    nwf_br = nwf[nwf["bedrooms"].isin(br_range)].groupby("bedrooms")["price_per_sqft"].median().reindex(br_range)

    x2 = np.arange(len(br_range))
    b3 = ax2.bar(x2 - w / 2, wf_br.values, width=w, color=SKY, label="Waterfront", zorder=3)
    b4 = ax2.bar(x2 + w / 2, nwf_br.values, width=w, color=AMBER, label="Non-Waterfront", zorder=3)

    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 14, f"${h:.0f}", ha="center", va="bottom",
                         fontsize=8.2, fontweight="bold", color=TEXT_PRI, parse_math=False)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{b} BR" for b in br_range], fontsize=10)
    ax2.yaxis.set_major_formatter(fmt_ppsf)
    ax2.set_ylim(0, 840)
    ax2.set_ylabel("Median Price per Sqft (USD)")
    ax2.set_title("Size-Controlled Premium: Median $/sqft by Bedrooms", fontsize=12, pad=12)
    ax2.legend(loc="upper right", frameon=True, fontsize=9)

    ax2.text(
        0.37, 0.89,
        f"Overall $/sqft: $519 vs $244 (2.13x)\nMann-Whitney U p = {p_ppsf:.1e}",
        transform=ax2.transAxes, ha="center", va="center", fontsize=8.6, color=TEXT_PRI, parse_math=False,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0f172a", edgecolor=EMERALD, alpha=0.95),
    )

    add_header_footer(
        fig,
        "H1: Waterfront Homes Command a 3.11x Median Price & 2.13x $/sqft Premium",
        "Buyers pay for both larger homes (+49% living area, 2.29x lot size) and a statistically significant view/location premium",
    )
    fig.savefig(FIG_DIR / "01_waterfront_premium.png")
    plt.close(fig)


def plot_02_build_decade_trends(df: pd.DataFrame):
    dec = df.groupby("decade").agg(
        count=("price", "count"),
        median_price=("price", "median"),
        median_ppsf=("price_per_sqft", "median"),
        median_sqft=("sqft_living", "median"),
    ).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2))
    fig.subplots_adjust(left=0.075, right=0.935, top=0.79, bottom=0.14, wspace=0.28)

    labels = [f"{d}s" for d in dec["decade"]]
    x = np.arange(len(dec))

    # Panel 1: Median Price (bars) + Median Living Sqft (line on twin axis)
    style_axes(ax1, grid_axis="y")
    bar_colors = [SKY if d <= 1920 else (AMBER if 1940 <= d <= 1960 else BLUE) for d in dec["decade"]]
    ax1.bar(x, dec["median_price"], width=0.62, color=bar_colors, alpha=0.9, label="Median Sale Price", zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax1.yaxis.set_major_formatter(fmt_usd_short)
    ax1.set_ylim(0, 680_000)
    ax1.set_ylabel("Median Sale Price (USD)")
    ax1.set_title("Median Sale Price & Home Size by Build Decade", fontsize=12, pad=12)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, dec["median_sqft"], color=EMERALD, marker="o", linewidth=2.4, markersize=5.5,
               label="Median Living Area (sqft)", zorder=5)
    ax1_r.set_ylabel("Median Living Area (sqft)", color=EMERALD)
    ax1_r.tick_params(axis="y", colors=EMERALD)
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["left"].set_visible(False)
    ax1_r.spines["right"].set_color(GRID)
    ax1_r.set_ylim(1000, 2900)
    ax1_r.grid(False)

    # Combined legend
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=8.5)

    ax1.annotate("Historic peak\n$550k (1,610 sqft)", xy=(0, 552000), xytext=(0.4, 615000),
                 arrowprops=dict(arrowstyle="->", color=SKY, lw=1.2), fontsize=8.3, color=SKY, fontweight="bold")
    ax1.annotate("1960s trough\n$380k", xy=(6, 382000), xytext=(4.6, 480000),
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2), fontsize=8.3, color=AMBER, fontweight="bold")

    # Panel 2: Median Price per Sqft by Decade
    style_axes(ax2, grid_axis="y")
    ax2.plot(x, dec["median_ppsf"], color=CORAL, marker="o", linewidth=2.8, markersize=6.5, zorder=4)
    ax2.fill_between(x, dec["median_ppsf"], 180, color=CORAL, alpha=0.14, zorder=2)

    for i, val in enumerate(dec["median_ppsf"]):
        if i in (0, 2, 6, 11):
            ax2.text(i, val + 11, f"${val:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
                     color=TEXT_PRI, parse_math=False)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax2.yaxis.set_major_formatter(fmt_ppsf)
    ax2.set_ylim(180, 405)
    ax2.set_ylabel("Median Price per Sqft (USD)")
    ax2.set_title("Price per Sqft Reveals the Location Effect", fontsize=12, pad=12)

    ax2.text(
        0.58, 0.80,
        "Pre-1930 homes hold the highest $/sqft\n($333-$351) in central Seattle areas.\nModern homes reach similar total prices\nmainly because they are ~50% larger.",
        transform=ax2.transAxes, ha="center", va="center", fontsize=8.5, color=TEXT_PRI, parse_math=False,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#0f172a", edgecolor=CORAL, alpha=0.95),
    )

    add_header_footer(
        fig,
        "H2: Build Year Follows a U-Shaped Price Curve (Spearman ρ = +0.10)",
        "Pre-1930 historic homes match 2010s new builds in median price ($550k vs $540k) despite being 34% smaller",
    )
    fig.savefig(FIG_DIR / "02_build_decade_trends.png")
    plt.close(fig)


def plot_03_renovation_impact(df: pd.DataFrame):
    nwf = df[df["waterfront"] == 0]
    wf = df[df["waterfront"] == 1]
    pre70_nwf = nwf[nwf["yr_built"] < 1970]
    pre70_wf = wf[wf["yr_built"] < 1970]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2))
    fig.subplots_adjust(left=0.075, right=0.95, top=0.79, bottom=0.14, wspace=0.25)

    # Panel 1: Median price comparison (All vs Pre-1970 controlled)
    style_axes(ax1, grid_axis="y")
    groups = [
        ("Non-WF\n(All)", nwf),
        ("Non-WF\n(Pre-1970)", pre70_nwf),
        ("Waterfront\n(All)", wf),
        ("Waterfront\n(Pre-1970)", pre70_wf),
    ]
    ren_meds, nren_meds, p_labels = [], [], []
    for _, sub in groups:
        r = sub[sub["is_renovated"] == 1]["price"]
        nr = sub[sub["is_renovated"] == 0]["price"]
        ren_meds.append(r.median())
        nren_meds.append(nr.median())
        p = stats.mannwhitneyu(r, nr, alternative="two-sided").pvalue
        pct = (r.median() / nr.median() - 1) * 100
        sig = f"p={p:.0e}" if p < 0.001 else f"p={p:.2f} (n.s.)"
        p_labels.append(f"{pct:+.0f}%\n{sig}")

    x = np.arange(len(groups))
    w = 0.35
    b1 = ax1.bar(x - w / 2, ren_meds, width=w, color=EMERALD, label="Renovated", zorder=3)
    b2 = ax1.bar(x + w / 2, nren_meds, width=w, color=SLATE_BAR, label="Not Renovated", zorder=3)

    for i, (r_val, nr_val, plbl) in enumerate(zip(ren_meds, nren_meds, p_labels)):
        top_v = max(r_val, nr_val)
        col = EMERALD if "n.s." not in plbl else AMBER
        ax1.text(i, top_v + 65000, plbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=9.5, fontweight="bold")
    ax1.yaxis.set_major_formatter(fmt_usd_short)
    ax1.set_ylim(0, 1_900_000)
    ax1.set_ylabel("Median Sale Price (USD)")
    ax1.set_title("Renovated vs. Not Renovated (Raw vs. Pre-1970 Controlled)", fontsize=11.5, pad=12)
    ax1.legend(loc="upper left", frameon=True, fontsize=9)

    ax1.text(
        0.26, 0.67,
        "Why raw WF looks lower:\nRenovated WF homes are 25 yrs\nolder (med 1942 vs 1967) with\nlower grade (8.5 vs 8.9).\nPre-1970 flips it (+24%, n.s.).",
        transform=ax1.transAxes, ha="center", va="center", fontsize=8.0, color=TEXT_PRI, parse_math=False,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0f172a", edgecolor=AMBER, alpha=0.95),
    )

    # Panel 2: Distribution of Years Before Renovation
    style_axes(ax2, grid_axis="y")
    ren_all = df[df["is_renovated"] == 1]
    yrs_before = ren_all["yr_renovated"] - ren_all["yr_built"]
    med_yrs = yrs_before.median()
    mean_yrs = yrs_before.mean()

    ax2.hist(yrs_before, bins=28, color=BLUE, edgecolor=BG_AX, alpha=0.88, zorder=3)
    ax2.axvline(med_yrs, color=AMBER, linestyle="--", linewidth=2.2, zorder=4, label=f"Median: {med_yrs:.0f} yrs")
    ax2.axvline(mean_yrs, color=CORAL, linestyle=":", linewidth=2.2, zorder=4, label=f"Mean: {mean_yrs:.1f} yrs")

    ax2.set_xlabel("Years Between Construction and Renovation")
    ax2.set_ylabel("Number of Renovated Homes")
    ax2.set_title(f"Renovation Timing Distribution (n = {len(ren_all):,} homes)", fontsize=11.5, pad=12)
    ax2.legend(loc="upper right", frameon=True, fontsize=9)

    add_header_footer(
        fig,
        "H3: Renovation Lifts Non-Waterfront Prices by +32% (and +41% Pre-1970)",
        "Apparent lower waterfront renovated median is build-era confounding (Simpson's paradox) and is not statistically significant",
    )
    fig.savefig(FIG_DIR / "03_renovation_impact.png")
    plt.close(fig)


def plot_04_zipcode_affordability(df: pd.DataFrame):
    z = df.groupby("zipcode").agg(
        count=("price", "count"),
        median_price=("price", "median"),
        median_ppsf=("price_per_sqft", "median"),
    ).sort_values("median_price", ascending=False)

    top10 = z.head(10).iloc[::-1]
    bot10 = z.tail(10).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2))
    fig.subplots_adjust(left=0.09, right=0.95, top=0.79, bottom=0.12, wspace=0.30)

    # Panel 1: Top 10 Most Expensive
    style_axes(ax1, grid_axis="x")
    y1 = np.arange(len(top10))
    bars1 = ax1.barh(y1, top10["median_price"], height=0.68, color=CORAL, alpha=0.9, zorder=3)
    for bar, (_, row) in zip(bars1, top10.iterrows()):
        w = bar.get_width()
        lbl = f"${w / 1e6:.2f}M  (${row['median_ppsf']:.0f}/sf)" if w >= 1e6 else f"${w / 1e3:,.0f}k  (${row['median_ppsf']:.0f}/sf)"
        ax1.text(w + 25000, bar.get_y() + bar.get_height() / 2, lbl, va="center", ha="left",
                 fontsize=8.3, fontweight="bold", color=TEXT_PRI, parse_math=False)

    ax1.set_yticks(y1)
    ax1.set_yticklabels([str(idx) for idx in top10.index], fontsize=9.5, fontweight="bold")
    ax1.xaxis.set_major_formatter(fmt_usd_short)
    ax1.set_xlim(0, 2_550_000)
    ax1.set_xlabel("Median Sale Price (USD)")
    ax1.set_title("Top 10 Most Expensive ZIP Codes", fontsize=12, pad=12)

    # Panel 2: Top 10 Most Affordable
    style_axes(ax2, grid_axis="x")
    y2 = np.arange(len(bot10))
    bars2 = ax2.barh(y2, bot10["median_price"], height=0.68, color=EMERALD, alpha=0.9, zorder=3)
    for bar, (_, row) in zip(bars2, bot10.iterrows()):
        w = bar.get_width()
        lbl = f"${w / 1e3:,.0f}k  (${row['median_ppsf']:.0f}/sf)"
        ax2.text(w + 5000, bar.get_y() + bar.get_height() / 2, lbl, va="center", ha="left",
                 fontsize=8.3, fontweight="bold", color=TEXT_PRI, parse_math=False)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([str(idx) for idx in bot10.index], fontsize=9.5, fontweight="bold")
    ax2.xaxis.set_major_formatter(fmt_usd_short)
    ax2.set_xlim(0, 390_000)
    ax2.set_xlabel("Median Sale Price (USD)")
    ax2.set_title("Top 10 Most Affordable ZIP Codes", fontsize=12, pad=12)

    add_header_footer(
        fig,
        "H4: An 8.1x Median Price Gap Separates King County's 70 ZIP Codes",
        "Medina (98039, $1.89M) and Bellevue (98004, $1.15M) top the market; South King County (98002, 98168) leads affordability ($235k)",
    )
    fig.savefig(FIG_DIR / "04_zipcode_affordability.png")
    plt.close(fig)


def plot_05_spatial_and_drivers(df: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.96, top=0.79, bottom=0.13, wspace=0.44)

    # Panel 1: Spatial Map of King County (lat/long colored by log price)
    style_axes(ax1, grid_axis=None)
    nwf = df[df["waterfront"] == 0]
    wf = df[df["waterfront"] == 1]

    sc = ax1.scatter(
        nwf["long"], nwf["lat"],
        c=nwf["price"], cmap="plasma", norm=LogNorm(vmin=180_000, vmax=2_200_000),
        s=5, alpha=0.55, linewidths=0, zorder=2,
    )
    ax1.scatter(
        wf["long"], wf["lat"],
        c=SKY, edgecolors="#ffffff", linewidths=0.5, s=26, alpha=0.95,
        label=f"Waterfront (n={len(wf)})", zorder=4,
    )

    cbar = fig.colorbar(sc, ax=ax1, fraction=0.042, pad=0.025)
    cbar.set_ticks([200_000, 400_000, 750_000, 1_200_000, 2_000_000])
    cbar.ax.set_yticklabels(["$200k", "$400k", "$750k", "$1.2M", "$2.0M"])
    cbar.ax.tick_params(colors=TEXT_SEC, labelsize=8.2)
    cbar.set_label("Sale Price (Log Scale)", color=TEXT_SEC, fontsize=8.8)

    # Label key luxury enclaves
    enclaves = [
        ("Medina\n(98039)", -122.23, 47.62, (-122.48, 47.69)),
        ("Bellevue\n(98004)", -122.20, 47.61, (-121.95, 47.68)),
        ("South King\n(Affordable)", -122.23, 47.31, (-121.93, 47.26)),
    ]
    for txt, lx, ly, (tx, ty) in enclaves:
        ax1.annotate(
            txt, xy=(lx, ly), xytext=(tx, ty),
            arrowprops=dict(arrowstyle="->", color=TEXT_PRI, lw=1.0),
            fontsize=8.2, fontweight="bold", color=TEXT_PRI,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", edgecolor=GRID, alpha=0.9),
            zorder=5,
        )

    ax1.set_xlim(-122.54, -121.70)
    ax1.set_ylim(47.15, 47.79)
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.set_title("King County Price Geography (North–South Gradient)", fontsize=11.8, pad=12)
    ax1.legend(loc="lower left", frameon=True, fontsize=8.8)

    # Panel 2: Top Price Drivers (Spearman vs Pearson Correlation)
    style_axes(ax2, grid_axis="x")
    features = [
        ("sqft_living", "Living Area (sqft)"),
        ("grade", "King County Grade"),
        ("sqft_living15", "Neighbor Living (15)"),
        ("sqft_above", "Above-Ground Sqft"),
        ("bathrooms", "Bathrooms"),
        ("lat", "Latitude (North)"),
        ("bedrooms", "Bedrooms"),
        ("view", "View Score"),
        ("waterfront", "Waterfront (0/1)"),
        ("yr_built", "Year Built"),
    ]
    rows = []
    for col, label in features:
        rows.append({
            "label": label,
            "spearman": df["price"].corr(df[col], method="spearman"),
            "pearson": df["price"].corr(df[col], method="pearson"),
        })
    corr_df = pd.DataFrame(rows).sort_values("spearman", ascending=True)

    y = np.arange(len(corr_df))
    h = 0.36
    ax2.barh(y + h / 2, corr_df["spearman"], height=h, color=BLUE, label="Spearman ρ (rank)", zorder=3)
    ax2.barh(y - h / 2, corr_df["pearson"], height=h, color=AMBER, alpha=0.85, label="Pearson r (linear)", zorder=3)

    for i, (_, r) in enumerate(corr_df.iterrows()):
        ax2.text(max(r["spearman"], r["pearson"]) + 0.015, i, f"ρ={r['spearman']:.2f}",
                 va="center", ha="left", fontsize=8.2, fontweight="bold", color=TEXT_PRI)

    ax2.set_yticks(y)
    ax2.set_yticklabels(corr_df["label"], fontsize=9)
    ax2.set_xlim(0, 0.85)
    ax2.set_xlabel("Correlation with Sale Price")
    ax2.set_title("Key Price Drivers Across All 21,596 Sales", fontsize=11.8, pad=12)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.6)

    add_header_footer(
        fig,
        "Spatial Price Gradient & Core Valuation Drivers in King County",
        "Living area (ρ = 0.64), construction grade (ρ = 0.66), and northern latitude (ρ = 0.46) dominate home valuations",
    )
    fig.savefig(FIG_DIR / "05_king_county_spatial_map.png")
    plt.close(fig)


def build_top_20_folium_map(df: pd.DataFrame):
    """Create a lightweight interactive Folium map of the actual top 20 properties by price."""
    top_all = df.nlargest(20, "price")
    top_wf = df[df["waterfront"] == 1].nlargest(20, "price")
    top_nwf = df[df["waterfront"] == 0].nlargest(20, "price")

    m = folium.Map(location=[df["lat"].mean(), df["long"].mean()], zoom_start=10, tiles="CartoDB dark_matter")

    fg_all = folium.FeatureGroup(name="Top 20 Overall (Highest Price)", show=True)
    fg_wf = folium.FeatureGroup(name="Top 20 Waterfront", show=True)
    fg_nwf = folium.FeatureGroup(name="Top 20 Non-Waterfront", show=False)

    def add_markers(subset, group, color):
        for _, row in subset.iterrows():
            popup_html = (
                f"<b>Price:</b> ${row['price']:,.0f}<br>"
                f"<b>$/sqft:</b> ${row['price_per_sqft']:,.0f}<br>"
                f"<b>Living:</b> {row['sqft_living']:,} sqft | <b>Grade:</b> {row['grade']}<br>"
                f"<b>Bed/Bath:</b> {int(row['bedrooms'])} / {row['bathrooms']}<br>"
                f"<b>ZIP:</b> {int(row['zipcode'])} | <b>Waterfront:</b> {'Yes' if row['waterfront'] else 'No'}"
            )
            folium.CircleMarker(
                location=[row["lat"], row["long"]],
                radius=7,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.85,
                popup=folium.Popup(popup_html, max_width=240),
            ).add_to(group)

    add_markers(top_all, fg_all, "#f43f5e")
    add_markers(top_wf, fg_wf, "#38bdf8")
    add_markers(top_nwf, fg_nwf, "#f59e0b")

    fg_all.add_to(m)
    fg_wf.add_to(m)
    fg_nwf.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    m.save(str(MAP_DIR / "top_20_properties_map.html"))


def main():
    df = load_clean_data()
    plot_01_waterfront_premium(df)
    plot_02_build_decade_trends(df)
    plot_03_renovation_impact(df)
    plot_04_zipcode_affordability(df)
    plot_05_spatial_and_drivers(df)
    build_top_20_folium_map(df)
    print(f"Exported 5 figures to {FIG_DIR} and 1 interactive map to {MAP_DIR}")


if __name__ == "__main__":
    main()
