# =============================================================================
# Şekil 1 / Figure 1 — Model akış şeması (SİMÜLASYON DEĞİL, sadece çizim)
#
# Bu script modeli koşmaz, hiçbir simülasyon import etmez. Yalnızca makalenin
# Figure 1'ini (etmen-tabanlı modelin akış diyagramını) matplotlib ile çizer.
# NOT: Makaledeki tüm figür etiketleri İngilizcedir; bu şeklin metinleri de
# İngilizce üretilir (yorumlar Türkçe kalır).
#
# Çalıştırma:   python make_fig1_schema.py
# Gereksinim:   matplotlib  (pip install matplotlib)
# Çıktı:        reports/figures/fig1_model_schema.png  (300 dpi, yayına hazır)
# =============================================================================

from pathlib import Path
import matplotlib
matplotlib.use("Agg")                       # ekran gerektirmez, dosyaya yazar
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# --- Çıktı yolu (script nerede olursa olsun reports/figures'a yazar) ---------
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports" / "figures" / "fig1_model_schema.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

# --- Renk körü dostu palet (Okabe-Ito) --------------------------------------
C_STATE = "#0072B2"   # mavi    — durum ve çapa
C_RULE  = "#009E73"   # yeşil   — konformite kuralı
C_NULL  = "#999999"   # gri     — boş (null) model
C_NET   = "#56B4E9"   # açık mavi— ağ
C_SHOCK = "#D55E00"   # turuncu — şok
C_PHASE = "#CC79A7"   # pembe   — fazlar
C_OUT   = "#E69F00"   # amber   — çıktı ölçütleri

# --- Tuval -------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.0, 8.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 15)
ax.axis("off")


def box(x, y, w, h, text, color, fs=9, text_color="white"):
    """Ortası (x, y) olan yuvarlatılmış bir kutu ve içine ortalanmış metin."""
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.16",
        linewidth=1.2, edgecolor=color, facecolor=color, alpha=0.92,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center",
            fontsize=fs, color=text_color, linespacing=1.4)


def arrow(x0, y0, x1, y1, color="#444444"):
    """(x0, y0) -> (x1, y1) düz ok."""
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16,
        linewidth=1.6, color=color, shrinkA=2, shrinkB=2,
    ))


# --- 1) State variable and personal-belief anchor ---------------------------
box(5, 14.1, 8.4, 1.4,
    "Agent state   xᵢ ∈ [0,1]   (AI job anxiety)\n"
    "+ fixed personal-belief anchor  βᵢ   (WVS Q110)",
    C_STATE, fs=9.5)
arrow(5, 13.4, 5, 12.75)

# --- 2) Update rule: conformity  vs  DeGroot null model ---------------------
box(3.05, 11.9, 3.7, 1.55,
    "Conformity update\n(k-dispersal, Eq. 3)\ncopies densest cluster",
    C_RULE, fs=8.7)
box(7.05, 11.9, 3.5, 1.55,
    "French–DeGroot\nnull model\n(averaging)",
    C_NULL, fs=8.7)
ax.text(5.05, 11.9, "vs", ha="center", va="center",
        fontsize=10, style="italic", color="#333333")
arrow(5, 11.05, 5, 10.4)

# --- 3) Homophilic network ---------------------------------------------------
box(5, 9.55, 8.0, 1.4,
    "Homophilic network   (SBM / Barabási–Albert)\n"
    "+ rewiring by anxiety similarity",
    C_NET, fs=9.3, text_color="#04304f")
arrow(5, 8.85, 5, 8.2)

# --- 4) Two-dimensional shock (t = 100) -------------------------------------
box(5, 7.25, 8.4, 1.7,
    "t = 100 :  two-dimensional shock\n"
    "Structural: ~27% subset jumps  (OECD)\n"
    "Social:  d → d_post   (conformity pressure ↑)",
    C_SHOCK, fs=8.7)
arrow(5, 6.4, 5, 5.75)

# --- 5) Three phases ---------------------------------------------------------
box(5, 4.9, 8.0, 1.25,
    "Three phases:  Warm-up (0–100)  →  Shock (100)  →  Adaptation (>100)",
    C_PHASE, fs=8.7)
arrow(5, 4.28, 5, 3.6)

# --- 6) Outcome measures -----------------------------------------------------
box(5, 2.65, 8.2, 1.6,
    "Outcome measures\n"
    "Polarization   F = Var(x) / [x̄(1 − x̄)]\n"
    "Basin probability  P(high)   (ensemble level)",
    C_OUT, fs=9.0, text_color="#412402")

# --- Feedback arrow: basin selection conditional on pre-shock state ----------
ax.add_patch(FancyArrowPatch(
    (9.35, 2.65), (9.35, 9.55),
    connectionstyle="arc3,rad=0.32",
    arrowstyle="-|>", mutation_scale=13,
    linewidth=1.2, color="#888888", linestyle=(0, (4, 3)),
))
ax.text(9.95, 6.1, "basin selection\nconditional on\npre-shock state",
        ha="center", va="center", fontsize=7.5,
        color="#666666", rotation=90)

# --- Title and save ----------------------------------------------------------
fig.suptitle("Figure 1. Model flow diagram", y=0.98, fontsize=11, fontweight="bold")
fig.savefig(OUT, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"[OK] Figure saved: {OUT}")
