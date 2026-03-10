"""
irriblend_validation.py
=======================
Módulo de Validación Gráfica — Fase 4 de irriblend-dsw-v1

Genera 6 figuras de validación científica para resultados Monte Carlo:

    Fig 1 — Convergencia MC (vol_bruto + CE)
    Fig 2 — Distribuciones de salida (histogramas + KDE + percentiles)
    Fig 3 — Correlaciones entre ejes de incertidumbre (scatter matrix)
    Fig 4 — ET₀ histórica SIAM: climatología interanual (26 años)
    Fig 5 — Boxplots por fuente de agua (CE, iones)
    Fig 6 — Panel ejecutivo resumen (listo para paper JCR)

Uso
---
    python irriblend_validation.py
    → Genera output/figures/ con 6 PNG de alta resolución (300 dpi)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import seaborn as sns

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# ESTILO GLOBAL — coherente con publicaciones hídricas / JCR
# ---------------------------------------------------------------------------

PALETTE = {
    "primary":   "#1B4F72",   # azul marino
    "secondary": "#2E86AB",   # azul medio
    "accent":    "#E67E22",   # naranja
    "danger":    "#C0392B",   # rojo
    "success":   "#1E8449",   # verde
    "light":     "#AED6F1",   # azul claro
    "neutral":   "#717D7E",   # gris
}

SOURCE_COLORS = ["#2E86AB", "#E67E22", "#1E8449"]

def _set_style():
    plt.rcParams.update({
        "font.family":       "DejaVu Sans",
        "font.size":         10,
        "axes.titlesize":    11,
        "axes.titleweight":  "bold",
        "axes.labelsize":    10,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.alpha":        0.3,
        "grid.linestyle":    "--",
        "figure.dpi":        150,
        "savefig.dpi":       300,
        "savefig.bbox":      "tight",
        "savefig.facecolor": "white",
    })

# ---------------------------------------------------------------------------
# FIG 1 — CONVERGENCIA MONTE CARLO
# ---------------------------------------------------------------------------

def plot_convergencia(result, output_dir: Path) -> Path:
    """
    Muestra cómo la media y el IQR se estabilizan con más iteraciones.
    Criterio de convergencia: δ < 1% en la media acumulada.
    """
    _set_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        "Convergencia Monte Carlo — Estabilización de estimadores",
        fontsize=13, fontweight="bold", y=1.02
    )

    variables = [
        ("vol_bruto_m3",  "Volumen bruto demandado [m³]",  PALETTE["primary"]),
        ("ce_mezcla",     "CE mezcla resultante [dS/m]",    PALETTE["accent"]),
    ]

    for ax, (var, label, color) in zip(axes, variables):
        arr = getattr(result, var)
        n   = len(arr)
        checkpoints = np.unique(np.round(
            np.geomspace(50, n, 60)
        ).astype(int))

        means  = [arr[:k].mean()                           for k in checkpoints]
        p10s   = [np.percentile(arr[:k], 10)               for k in checkpoints]
        p90s   = [np.percentile(arr[:k], 90)               for k in checkpoints]

        ax.fill_between(checkpoints, p10s, p90s,
                        alpha=0.15, color=color, label="P10–P90")
        ax.plot(checkpoints, means,
                color=color, lw=2.0, label="Media acumulada")
        ax.axhline(arr.mean(), color=color, lw=1.0,
                   linestyle=":", alpha=0.6, label=f"Media final: {arr.mean():,.1f}")

        # Marcar umbral de convergencia
        final_mean = arr.mean()
        for i, (k, m) in enumerate(zip(checkpoints, means)):
            if abs(m - final_mean) / final_mean < 0.01 and k > 200:
                ax.axvline(k, color=PALETTE["success"], lw=1.5,
                           linestyle="--", alpha=0.8)
                ax.annotate(f"Convergido\n(n={k:,})",
                            xy=(k, m), xytext=(k + n*0.05, m),
                            fontsize=8, color=PALETTE["success"],
                            arrowprops=dict(arrowstyle="->", color=PALETTE["success"]))
                break

        ax.set_xlabel("Número de iteraciones")
        ax.set_ylabel(label)
        ax.set_title(f"Convergencia — {label.split('[')[0].strip()}")
        ax.legend(fontsize=8)
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x):,}")
        )

    plt.tight_layout()
    path = output_dir / "fig1_convergencia.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✅ Fig 1 guardada: {path.name}")
    return path


# ---------------------------------------------------------------------------
# FIG 2 — DISTRIBUCIONES DE SALIDA
# ---------------------------------------------------------------------------

def plot_distribuciones(result, output_dir: Path) -> Path:
    """
    Histogramas + KDE con percentiles P10/P50/P90 para variables clave.
    """
    _set_style()
    variables = [
        ("vol_bruto_m3", "Volumen bruto [m³]",     PALETTE["primary"]),
        ("ce_mezcla",    "CE mezcla [dS/m]",        PALETTE["accent"]),
        ("et0_samples",  "ET₀ campaña [mm]",         PALETTE["secondary"]),
        ("kc_samples",   "Kc muestreado",            PALETTE["success"]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "Distribuciones de salida Monte Carlo — 10.000 iteraciones",
        fontsize=13, fontweight="bold"
    )

    for ax, (var, label, color) in zip(axes.flat, variables):
        arr  = getattr(result, var)
        p10  = np.percentile(arr, 10)
        p50  = np.percentile(arr, 50)
        p90  = np.percentile(arr, 90)
        mean = arr.mean()

        # Histograma + KDE
        ax.hist(arr, bins=60, color=color, alpha=0.35,
                density=True, edgecolor="white", linewidth=0.3)

        # KDE manual con scipy
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(arr, bw_method=0.15)
        x   = np.linspace(arr.min(), arr.max(), 500)
        ax.plot(x, kde(x), color=color, lw=2.0)

        # Percentiles
        for pct, pval, ls in [
            (10,  p10,  "--"),
            (50,  p50,  "-"),
            (90,  p90,  "--"),
        ]:
            lbl = f"P{pct}: {pval:,.1f}"
            val = pval
            ax.axvline(val, color=color, linestyle=ls,
                       lw=1.4, alpha=0.85, label=lbl)  # noqa

        ax.axvline(mean, color=PALETTE["danger"],
                   lw=1.6, linestyle=":", label=f"Media: {mean:,.1f}")

        # Zona P10–P90 sombreada
        ax.fill_between(x,
                        np.where((x >= p10) & (x <= p90), kde(x), 0),
                        alpha=0.12, color=color)

        ax.set_xlabel(label)
        ax.set_ylabel("Densidad de probabilidad")
        ax.set_title(label)
        ax.legend(fontsize=7.5, loc="upper right")

        # CV en esquina
        cv = arr.std() / arr.mean() * 100
        ax.text(0.02, 0.97, f"CV = {cv:.1f}%",
                transform=ax.transAxes, fontsize=8,
                va="top", color=PALETTE["neutral"],
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

    plt.tight_layout()
    path = output_dir / "fig2_distribuciones.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✅ Fig 2 guardada: {path.name}")
    return path


# ---------------------------------------------------------------------------
# FIG 3 — CORRELACIONES ENTRE EJES
# ---------------------------------------------------------------------------

def plot_correlaciones(result, output_dir: Path) -> Path:
    """
    Scatter matrix entre ET₀, Kc, CE mezcla y Vol bruto.
    Muestra independencia/dependencia entre ejes de incertidumbre.
    """
    _set_style()

    # Muestra de 2000 puntos para velocidad
    idx = np.random.choice(result.n_iter, 2000, replace=False)
    df_corr = pd.DataFrame({
        "ET₀ [mm]":    result.et0_samples[idx],
        "Kc":          result.kc_samples[idx],
        "CE [dS/m]":   result.ce_mezcla[idx],
        "Vol [hm³]":   result.vol_bruto_m3[idx] / 1e6,
    })

    fig, axes = plt.subplots(4, 4, figsize=(12, 11))
    fig.suptitle(
        "Correlaciones entre ejes de incertidumbre Monte Carlo",
        fontsize=13, fontweight="bold"
    )

    cols = df_corr.columns.tolist()
    colors_scatter = [PALETTE["primary"], PALETTE["accent"],
                      PALETTE["success"], PALETTE["secondary"]]

    for i, col_y in enumerate(cols):
        for j, col_x in enumerate(cols):
            ax = axes[i, j]
            if i == j:
                # Diagonal: histograma
                ax.hist(df_corr[col_x], bins=40,
                        color=colors_scatter[i], alpha=0.7, edgecolor="white")
                ax.set_ylabel("")
            elif i > j:
                # Triángulo inferior: scatter
                ax.scatter(df_corr[col_x], df_corr[col_y],
                           alpha=0.15, s=4,
                           color=colors_scatter[i])
                # Línea de tendencia
                z = np.polyfit(df_corr[col_x], df_corr[col_y], 1)
                p = np.poly1d(z)
                xr = np.linspace(df_corr[col_x].min(), df_corr[col_x].max(), 100)
                ax.plot(xr, p(xr), color=PALETTE["danger"],
                        lw=1.2, alpha=0.8)
            else:
                # Triángulo superior: correlación de Pearson
                r = df_corr[col_x].corr(df_corr[col_y])
                ax.set_facecolor(plt.cm.RdYlGn(0.5 + r * 0.5))
                ax.text(0.5, 0.5, f"r = {r:.3f}",
                        transform=ax.transAxes,
                        ha="center", va="center",
                        fontsize=12, fontweight="bold",
                        color="white" if abs(r) > 0.4 else "black")
                ax.set_xticks([])
                ax.set_yticks([])

            if i == 3:
                ax.set_xlabel(col_x, fontsize=8)
            if j == 0:
                ax.set_ylabel(col_y, fontsize=8)
            ax.tick_params(labelsize=7)

    plt.tight_layout()
    path = output_dir / "fig3_correlaciones.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✅ Fig 3 guardada: {path.name}")
    return path


# ---------------------------------------------------------------------------
# FIG 4 — ET₀ HISTÓRICA SIAM (26 años)
# ---------------------------------------------------------------------------

def plot_et0_historica(time_series_df: pd.DataFrame, output_dir: Path) -> Path:
    """
    Climatología interanual de ET₀ desde los 26 años SIAM CA42.
    Muestra variabilidad real que alimenta el bootstrap Monte Carlo.
    """
    _set_style()
    df = time_series_df.copy()
    df["year"]  = df.index.year
    df["month"] = df.index.month

    fig = plt.figure(figsize=(14, 10))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)
    fig.suptitle(
        "Climatología ET₀ — Estación SIAM CA42 Balsapintada (1999–2026)",
        fontsize=13, fontweight="bold"
    )

    # Panel A: ET₀ anual (barras)
    ax1 = fig.add_subplot(gs[0, :])
    et0_anual = df.groupby("year")["et0"].sum()
    colors_bar = [PALETTE["danger"] if v < et0_anual.quantile(0.25)
                  else PALETTE["success"] if v > et0_anual.quantile(0.75)
                  else PALETTE["secondary"]
                  for v in et0_anual]
    bars = ax1.bar(et0_anual.index, et0_anual.values,
                   color=colors_bar, alpha=0.85, edgecolor="white", width=0.7)
    ax1.axhline(et0_anual.mean(), color=PALETTE["primary"],
                lw=2, linestyle="--", label=f"Media = {et0_anual.mean():.0f} mm/año")
    ax1.fill_between(
        et0_anual.index,
        et0_anual.mean() - et0_anual.std(),
        et0_anual.mean() + et0_anual.std(),
        alpha=0.10, color=PALETTE["primary"], label="±1σ"
    )
    ax1.set_xlabel("Año")
    ax1.set_ylabel("ET₀ acumulada anual [mm]")
    ax1.set_title("A — ET₀ interanual (base del bootstrap Monte Carlo)")
    ax1.legend(fontsize=9)
    legend_patches = [
        Patch(color=PALETTE["danger"],    label="Año seco (Q25)"),
        Patch(color=PALETTE["secondary"], label="Año normal"),
        Patch(color=PALETTE["success"],   label="Año húmedo (Q75)"),
    ]
    ax1.legend(handles=legend_patches + [
        Line2D([0],[0], color=PALETTE["primary"], lw=2, linestyle="--",
               label=f"Media = {et0_anual.mean():.0f} mm/año")
    ], fontsize=8)

    # Panel B: ET₀ mensual media ± σ
    ax2 = fig.add_subplot(gs[1, 0])
    et0_mensual = df.groupby("month")["et0"].agg(["mean", "std"])
    meses = ["Ene","Feb","Mar","Abr","May","Jun",
             "Jul","Ago","Sep","Oct","Nov","Dic"]
    ax2.bar(range(1, 13), et0_mensual["mean"],
            color=PALETTE["secondary"], alpha=0.75,
            edgecolor="white", label="ET₀ media diaria")
    ax2.errorbar(range(1, 13), et0_mensual["mean"],
                 yerr=et0_mensual["std"],
                 fmt="none", color=PALETTE["primary"],
                 capsize=4, lw=1.5, label="±1σ")
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(meses, rotation=45, fontsize=8)
    ax2.set_ylabel("ET₀ media diaria [mm/día]")
    ax2.set_title("B — Estacionalidad ET₀ (media diaria mensual)")
    ax2.legend(fontsize=8)

    # Panel C: distribución ET₀ campaña (abr–sep)
    ax3 = fig.add_subplot(gs[1, 1])
    mask_camp = (df["month"] >= 4) & (df["month"] <= 9)
    et0_camp  = df[mask_camp].groupby("year")["et0"].sum()
    et0_camp  = et0_camp[df[mask_camp].groupby("year")["et0"].count() >= 150]

    ax3.hist(et0_camp.values, bins=12,
             color=PALETTE["accent"], alpha=0.75,
             edgecolor="white", density=True)

    from scipy.stats import norm as sp_norm
    mu, sigma = et0_camp.mean(), et0_camp.std()
    x = np.linspace(et0_camp.min() - 50, et0_camp.max() + 50, 300)
    ax3.plot(x, sp_norm.pdf(x, mu, sigma),
             color=PALETTE["primary"], lw=2,
             label=f"Normal(μ={mu:.0f}, σ={sigma:.0f})")
    ax3.axvline(mu, color=PALETTE["primary"], lw=1.5, linestyle="--")
    ax3.axvline(np.percentile(et0_camp, 10), color=PALETTE["danger"],
                lw=1.2, linestyle=":", label=f"P10={np.percentile(et0_camp,10):.0f}")
    ax3.axvline(np.percentile(et0_camp, 90), color=PALETTE["success"],
                lw=1.2, linestyle=":", label=f"P90={np.percentile(et0_camp,90):.0f}")
    ax3.set_xlabel("ET₀ campaña abr–sep [mm]")
    ax3.set_ylabel("Densidad")
    ax3.set_title(f"C — Distribución ET₀ campaña ({len(et0_camp)} años)")
    ax3.legend(fontsize=8)

    path = output_dir / "fig4_et0_historica.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✅ Fig 4 guardada: {path.name}")
    return path


# ---------------------------------------------------------------------------
# FIG 5 — BOXPLOTS POR FUENTE DE AGUA
# ---------------------------------------------------------------------------

def plot_fuentes_agua(result, output_dir: Path) -> Path:
    """
    Distribuciones de CE e iones por fuente + proporciones de mezcla Dirichlet.
    """
    _set_style()

    n_sources = len(result.sources)
    n_ions    = len(result.ions_mezcla)
    n_panels  = 1 + n_ions + 1  # CE + iones + proporciones

    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 6))
    if n_panels == 1:
        axes = [axes]

    fig.suptitle(
        "Distribuciones por fuente de agua — Muestreo Monte Carlo",
        fontsize=13, fontweight="bold"
    )

    # Panel CE por fuente
    ax = axes[0]
    ce_data  = [src.sample_ce(5000, np.random.default_rng(99))
                for src in result.sources]
    labels   = [src.nombre.replace("_", "\n") for src in result.sources]
    bp = ax.boxplot(ce_data, labels=labels, patch_artist=True,
                    medianprops=dict(color="white", lw=2),
                    whiskerprops=dict(lw=1.5),
                    flierprops=dict(marker=".", markersize=2, alpha=0.3))
    for patch, color in zip(bp["boxes"], SOURCE_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_ylabel("CE [dS/m]")
    ax.set_title("CE por fuente")
    ax.axhline(3.0, color=PALETTE["danger"], lw=1.2,
               linestyle="--", label="Umbral maíz (3 dS/m)")
    ax.legend(fontsize=8)

    # Paneles iones
    for idx_ion, (ion, arr_mezcla) in enumerate(result.ions_mezcla.items()):
        ax = axes[1 + idx_ion]
        ion_data = [src.sample_ion(ion, 5000, np.random.default_rng(99))
                    for src in result.sources]
        bp = ax.boxplot(ion_data, labels=labels, patch_artist=True,
                        medianprops=dict(color="white", lw=2),
                        whiskerprops=dict(lw=1.5),
                        flierprops=dict(marker=".", markersize=2, alpha=0.3))
        for patch, color in zip(bp["boxes"], SOURCE_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_ylabel(f"{ion} [mg/L]")
        ax.set_title(f"Ion {ion} por fuente")

    # Panel proporciones Dirichlet
    ax = axes[-1]
    for i, (src, color) in enumerate(zip(result.sources, SOURCE_COLORS)):
        pcts = result.percents[:, i] * 100
        ax.violinplot(pcts, positions=[i], showmedians=True,
                      showextrema=True)
    vp_parts = ax.violinplot(
        [result.percents[:, i] * 100 for i in range(n_sources)],
        positions=range(n_sources),
        showmedians=True
    )
    for pc, color in zip(vp_parts["bodies"], SOURCE_COLORS):
        pc.set_facecolor(color)
        pc.set_alpha(0.6)

    ax.set_xticks(range(n_sources))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Proporción en mezcla [%]")
    ax.set_title("Proporciones (Dirichlet)")
    # Marcar nominales
    for i, src in enumerate(result.sources):
        ax.axhline(src.percent_nom * 100,
                   color=SOURCE_COLORS[i], lw=1, linestyle=":",
                   alpha=0.8)

    plt.tight_layout()
    path = output_dir / "fig5_fuentes_agua.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✅ Fig 5 guardada: {path.name}")
    return path


# ---------------------------------------------------------------------------
# FIG 6 — PANEL EJECUTIVO (listo para paper JCR)
# ---------------------------------------------------------------------------

def plot_panel_ejecutivo(result, output_dir: Path) -> Path:
    """
    Panel 2×3 de alta calidad con los resultados más relevantes para publicación.
    """
    _set_style()
    fig = plt.figure(figsize=(16, 10))
    gs  = gridspec.GridSpec(2, 3, figure=fig,
                             hspace=0.42, wspace=0.38)
    fig.suptitle(
        "irriblend-dsw — Análisis de Incertidumbre Monte Carlo (n=10.000)\n"
        "Comunidad de Regantes · Estación SIAM CA42 Balsapintada, Murcia",
        fontsize=12, fontweight="bold"
    )

    from scipy.stats import gaussian_kde

    # --- A: Distribución volumen bruto ---
    ax1 = fig.add_subplot(gs[0, 0])
    arr = result.vol_bruto_m3 / 1e6  # hm³
    kde = gaussian_kde(arr, bw_method=0.15)
    x   = np.linspace(arr.min(), arr.max(), 400)
    ax1.fill_between(x, kde(x), alpha=0.25, color=PALETTE["primary"])
    ax1.plot(x, kde(x), color=PALETTE["primary"], lw=2)
    for pct, ls in [(10, ":"), (50, "-"), (90, ":")]:
        v = np.percentile(arr, pct)
        ax1.axvline(v, color=PALETTE["accent"], lw=1.4,
                    linestyle=ls, label=f"P{pct}={v:.2f}")
    ax1.set_xlabel("Volumen bruto [hm³]")
    ax1.set_ylabel("Densidad")
    ax1.set_title("A — Demanda hídrica bruta")
    ax1.legend(fontsize=7.5)

    # --- B: Distribución CE mezcla ---
    ax2 = fig.add_subplot(gs[0, 1])
    arr_ce = result.ce_mezcla
    kde_ce = gaussian_kde(arr_ce, bw_method=0.15)
    x_ce   = np.linspace(arr_ce.min(), arr_ce.max(), 400)
    ax2.fill_between(x_ce, kde_ce(x_ce), alpha=0.25, color=PALETTE["accent"])
    ax2.plot(x_ce, kde_ce(x_ce), color=PALETTE["accent"], lw=2)
    ax2.axvline(3.0, color=PALETTE["danger"], lw=2,
                linestyle="--", label="Umbral maíz")
    risk = (arr_ce > 3.0).mean() * 100
    ax2.fill_between(x_ce,
                     np.where(x_ce > 3.0, kde_ce(x_ce), 0),
                     alpha=0.35, color=PALETTE["danger"],
                     label=f"Riesgo: {risk:.1f}%")
    ax2.set_xlabel("CE mezcla [dS/m]")
    ax2.set_ylabel("Densidad")
    ax2.set_title("B — Calidad agua mezclada")
    ax2.legend(fontsize=7.5)

    # --- C: Proporciones mezcla (violin) ---
    ax3 = fig.add_subplot(gs[0, 2])
    vp = ax3.violinplot(
        [result.percents[:, i] * 100 for i in range(len(result.sources))],
        showmedians=True, showextrema=True
    )
    for pc, color in zip(vp["bodies"], SOURCE_COLORS):
        pc.set_facecolor(color)
        pc.set_alpha(0.65)
    vp["cmedians"].set_color("white")
    vp["cmedians"].set_linewidth(2)
    ax3.set_xticks(range(1, len(result.sources) + 1))
    ax3.set_xticklabels(
        [s.nombre.replace("_", "\n") for s in result.sources],
        fontsize=7.5
    )
    ax3.set_ylabel("Proporción [%]")
    ax3.set_title("C — Proporciones de mezcla (Dirichlet)")

    # --- D: ET₀ vs Vol bruto (scatter con densidad) ---
    ax4 = fig.add_subplot(gs[1, 0])
    idx = np.random.choice(result.n_iter, 1500, replace=False)
    sc  = ax4.scatter(
        result.et0_samples[idx],
        result.vol_bruto_m3[idx] / 1e6,
        c=result.kc_samples[idx],
        cmap="YlOrRd", alpha=0.4, s=8,
        vmin=result.kc_samples.min(),
        vmax=result.kc_samples.max(),
    )
    plt.colorbar(sc, ax=ax4, label="Kc", shrink=0.8)
    ax4.set_xlabel("ET₀ campaña [mm]")
    ax4.set_ylabel("Volumen bruto [hm³]")
    ax4.set_title("D — ET₀ × Vol bruto (color=Kc)")

    # --- E: CE vs proporciones (scatter 3 fuentes) ---
    ax5 = fig.add_subplot(gs[1, 1])
    for i, (src, color) in enumerate(zip(result.sources, SOURCE_COLORS)):
        ax5.scatter(
            result.percents[idx, i] * 100,
            result.ce_mezcla[idx],
            color=color, alpha=0.3, s=6,
            label=src.nombre.replace("_", " ")
        )
    ax5.axhline(3.0, color=PALETTE["danger"],
                lw=1.2, linestyle="--")
    ax5.set_xlabel("Proporción fuente [%]")
    ax5.set_ylabel("CE mezcla [dS/m]")
    ax5.set_title("E — CE vs proporción por fuente")
    ax5.legend(fontsize=6.5)

    # --- F: Tabla de percentiles clave ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    pct_labels = ["P5", "P10", "P25", "P50", "P75", "P90", "P95"]
    data_table = [
        ["Vol bruto [hm³]"] + [
            f"{np.percentile(result.vol_bruto_m3, int(p[1:]))/1e6:.2f}"
            for p in pct_labels
        ],
        ["CE mezcla [dS/m]"] + [
            f"{np.percentile(result.ce_mezcla, int(p[1:])):.2f}"
            for p in pct_labels
        ],
        ["ET₀ camp. [mm]"] + [
            f"{np.percentile(result.et0_samples, int(p[1:])):.0f}"
            for p in pct_labels
        ],
        ["Kc"] + [
            f"{np.percentile(result.kc_samples, int(p[1:])):.3f}"
            for p in pct_labels
        ],
    ]
    col_labels = ["Variable"] + pct_labels
    tbl = ax6.table(
        cellText=data_table,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.5)
    tbl.scale(1, 1.6)
    # Cabecera
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor(PALETTE["primary"])
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    # Filas alternas
    for i in range(1, len(data_table) + 1):
        for j in range(len(col_labels)):
            tbl[i, j].set_facecolor("#EBF5FB" if i % 2 == 0 else "white")
    ax6.set_title("F — Tabla de percentiles", fontweight="bold", pad=8)

    path = output_dir / "fig6_panel_ejecutivo.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✅ Fig 6 guardada: {path.name}")
    return path


# ---------------------------------------------------------------------------
# RUNNER PRINCIPAL
# ---------------------------------------------------------------------------

def generate_all_figures(
    result,
    time_series_df: pd.DataFrame,
    output_dir: str | Path = "/tmp/irriblend_figures",
) -> list[Path]:
    """
    Genera las 6 figuras de validación y las guarda en output_dir.

    Retorna lista de rutas de los archivos generados.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*55}")
    print(f"GENERANDO FIGURAS DE VALIDACIÓN")
    print(f"Destino: {output_dir}")
    print(f"{'='*55}")

    paths = []
    paths.append(plot_convergencia(result,     output_dir))
    paths.append(plot_distribuciones(result,   output_dir))
    paths.append(plot_correlaciones(result,    output_dir))
    paths.append(plot_et0_historica(time_series_df, output_dir))
    paths.append(plot_fuentes_agua(result,     output_dir))
    paths.append(plot_panel_ejecutivo(result,  output_dir))

    print(f"\n✅ {len(paths)} figuras generadas en {output_dir}/")
    return paths


# ---------------------------------------------------------------------------
# SMOKE TEST
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sys.path.insert(0, "/mnt/user-data/outputs")
    from irriblend_timeseries import TimeSeriesLoader
    from irriblend_montecarlo import MonteCarloSimulator, WaterSourceConfig

    # Cargar datos reales
    ts = TimeSeriesLoader("/mnt/user-data/outputs/climate_data.xlsx")
    df = ts.get_daily_etc(crop="maiz", kc_stage="mid")

    # Fuentes representativas Murcia
    sources = [
        WaterSourceConfig("Trasvase_Tajo_Segura", ce_mean=0.85, ce_cv=0.18,
                          percent_nom=0.45, percent_cv=0.12,
                          ions={"Cl": (55.0, 0.22), "Na": (30.0, 0.20), "SO4": (90.0, 0.18)}),
        WaterSourceConfig("Agua_Regenerada",      ce_mean=2.40, ce_cv=0.22,
                          percent_nom=0.35, percent_cv=0.15,
                          ions={"Cl": (185.0, 0.28), "Na": (95.0, 0.25), "SO4": (180.0, 0.20)}),
        WaterSourceConfig("Pozo_Local",           ce_mean=3.80, ce_cv=0.25,
                          percent_nom=0.20, percent_cv=0.18,
                          ions={"Cl": (310.0, 0.30), "Na": (155.0, 0.28), "SO4": (290.0, 0.25)}),
    ]

    sim    = MonteCarloSimulator(df, n_iter=10_000, seed=42)
    result = sim.run(sources, parcels_ha=250.0, crop="maiz",
                     start_date="2024-04-01", end_date="2024-09-30", verbose=False)

    paths = generate_all_figures(result, df, output_dir="/tmp/irriblend_figures")
    print("\nFiguras listas para revisión científica.")
