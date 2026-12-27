import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Preformatted, Table, TableStyle,
                                Image, PageBreak, KeepTogether)

HERE = Path(__file__).parent
FIG = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "explainer_figs"
FIG.mkdir(exist_ok=True)
OUT = HERE / "HCSD_P12_code_explainer.pdf"

TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
SERIES = {"Z_ang": "#257de0", "W_ang": "#f47230", "W_gauss": "#00b894",
          "Wp_coarse": "#f2a600", "Wp_middle": "#ee7fac", "Wp_fine": "#008a17"}
MARK = {"Z_ang": "o", "W_ang": "s", "W_gauss": "D", "Wp_coarse": "^", "Wp_middle": "v", "Wp_fine": "P"}

# Full run (100 anchors x 10 variants per condition), copied from the main-loop progress log.
# (retained share, mean pairwise ArcFace cos among variants)
C_LIST = [0.95, 0.85, 0.7, 0.55, 0.4]
LOG = {
    "Z_ang":     [(0.986, 0.618), (0.780, 0.395), (0.541, 0.281), (0.353, 0.196), (0.273, 0.164)],
    "W_ang":     [(1.000, 0.908), (1.000, 0.799), (0.987, 0.666), (0.903, 0.562), (0.790, 0.485)],
    "W_gauss":   [(1.000, 0.909), (1.000, 0.805), (1.000, 0.692), (0.994, 0.613), (0.981, 0.547)],
    "Wp_coarse": [(1.000, 0.972), (1.000, 0.942), (0.998, 0.903), (0.995, 0.868), (0.994, 0.847)],
    "Wp_middle": [(1.000, 0.956), (1.000, 0.904), (1.000, 0.834), (0.998, 0.774), (0.988, 0.724)],
    "Wp_fine":   [(1.000, 0.972), (1.000, 0.932), (1.000, 0.886), (1.000, 0.845), (1.000, 0.811)],
}
COS_ANCHOR = {
    "Z_ang":     [0.744, 0.556, 0.439, 0.337, 0.296],
    "W_ang":     [0.943, 0.867, 0.761, 0.669, 0.590],
    "W_gauss":   [0.947, 0.884, 0.810, 0.755, 0.708],
    "Wp_coarse": [0.981, 0.954, 0.911, 0.872, 0.838],
    "Wp_middle": [0.974, 0.938, 0.886, 0.833, 0.784],
    "Wp_fine":   [0.984, 0.960, 0.928, 0.894, 0.864],
}
SAFE = (1.000, 0.790, 0.859)


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_pipeline(path):
    steps = [
        ("1  Setup", "pip installs, ORT-GPU fix,\nclone StyleGAN2-ADA,\nffhq.pkl"),
        ("2  Config", "RUN_MODE, anchors, K,\nc_min list, methods,\nψ, FMR, output dir"),
        ("3  Load models", "G_ema + w̄, InsightFace\nbuffalo_l (CUDA), LPIPS,\nenv.json"),
        ("5  Utilities", "synth, embed, LPIPS,\nangular_perturb,\nEq. 6 bound"),
        ("7  Anchors + τ", "100 anchors, 500 cal.\nidentities, τ at\nFMR 1e-3"),
        ("10  variants()", "7 perturbation\nmethods, paired\nrandom draws"),
        ("12  Main loop", "31 conditions x 100 x 10\nimages → metrics →\nparquet (resumable)"),
        ("14-19  Analysis", "bootstrap CIs, plots,\ngrids, summary,\nzip download"),
    ]
    fig, ax = plt.subplots(figsize=(10, 2.9))
    ax.set_xlim(0, 4); ax.set_ylim(0, 2); ax.axis("off")
    w, h = 0.88, 0.78
    for i, (t, d) in enumerate(steps):
        r, c = divmod(i, 4)
        x, y = c + 0.06, 1.1 - r * 1.0
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.05",
                                    fc="#f4f7fc", ec="#257de0", lw=1.2))
        ax.text(x + w / 2, y + h - 0.13, t, ha="center", va="center", fontsize=9, weight="bold", color=TEXT)
        ax.text(x + w / 2, y + 0.3, d, ha="center", va="center", fontsize=7.4, color=TEXT2, linespacing=1.25)
        if c < 3:
            ax.annotate("", (x + w + 0.12, y + h / 2), (x + w + 0.005, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1))
    ym = (0.1 + h + 1.1) / 2
    ax.plot([3.06 + w / 2, 3.06 + w / 2, 0.06 + w / 2], [1.1, ym, ym], color=TEXT2, lw=1)
    ax.annotate("", (0.06 + w / 2, 0.1 + h + 0.005), (0.06 + w / 2, ym),
                arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1))
    plt.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_geometry(path):
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.9))
    ax = axs[0]
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color=GRID, lw=1.2)
    c_min = 0.55
    a = np.arccos(c_min)
    arc = np.linspace(-a, a, 100)
    ax.plot(np.cos(arc), np.sin(arc), color="#f47230", lw=4, alpha=0.35, solid_capstyle="round")
    ax.annotate("", (1, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=1.6))
    ax.text(0.5, -0.1, "d = w - w̄  (|d| = r)", ha="center", fontsize=8, color=TEXT)
    cs = 0.7
    p = np.array([cs, np.sqrt(1 - cs ** 2)])
    ax.annotate("", p, (0, 0), arrowprops=dict(arrowstyle="-|>", color="#f47230", lw=1.6))
    ax.text(p[0] + 0.04, p[1] + 0.05, "d' = r(c·u + √(1-c²)·n)", fontsize=8, color=TEXT)
    ax.plot([1, p[0]], [0, p[1]], color=TEXT2, lw=1, ls="--")
    ax.text(0.9, 0.36, "Δ", fontsize=9, color=TEXT2)
    ax.annotate("", (0, 0.55), (0, 0), arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1))
    ax.text(0.03, 0.58, "n ⊥ u", fontsize=8, color=TEXT2)
    ax.text(np.cos(a) + 0.05, -np.sin(a) - 0.12, f"cos = c_min = {c_min}", fontsize=8, color="#c2541b")
    ax.plot([0], [0], "o", color=TEXT, ms=4)
    ax.text(-0.08, -0.12, "w̄", fontsize=9, color=TEXT)
    ax.set_title("W_ang: rotate the offset from the mean face\n(c ~ U(c_min, 1), norm kept)", fontsize=9, color=TEXT)
    ax.set_aspect("equal"); ax.set_xlim(-0.35, 1.45); ax.set_ylim(-1.05, 1.15); ax.axis("off")

    ax = axs[1]
    c = np.linspace(0.3, 1.0, 200)
    frac_ang = (1 - c) / 2
    ax.plot(c, frac_ang, color="#f47230", lw=2, label="W_ang")
    ax.plot(c, np.full_like(c, 1 / 512), color="#00b894", lw=2, label="W_gauss (expected)")
    for cc in C_LIST:
        ax.plot(cc, (1 - cc) / 2, "o", color="#f47230", ms=8, mec="white", mew=1.5)
    ax.text(0.42, 0.335, "W_ang", fontsize=8, color=TEXT)
    ax.text(0.62, 0.02, "W_gauss ≈ 1/512", fontsize=8, color=TEXT)
    ax.set_xlabel("c (sampled cosine)", fontsize=8, color=TEXT2)
    ax.set_ylabel("share of |Δ|² pointing toward w̄", fontsize=8, color=TEXT2)
    ax.set_title("Same step size, different direction:\nW_ang steps partly toward the average face", fontsize=9, color=TEXT)
    ax.invert_xaxis(); style_axes(ax)
    plt.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_tradeoff(path):
    fig, (ax, az) = plt.subplots(1, 2, figsize=(10.4, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for a in (ax, az):
        for m, pts in LOG.items():
            ret = np.array([p[0] for p in pts]); var = 1 - np.array([p[1] for p in pts])
            a.plot(var, ret, color=SERIES[m], lw=2, marker=MARK[m], ms=7, mec="white", mew=1.2, label=m, zorder=3)
        a.plot(1 - SAFE[1], SAFE[0], marker="*", ms=14, color=TEXT, mec="white", mew=1.0, ls="none",
               label="W_ang_safe (Eq. 6)", zorder=4)
        style_axes(a)
    v = lambda m, i: 1 - LOG[m][i][1]
    r = lambda m, i: LOG[m][i][0]
    ax.text(v("Z_ang", 4), r("Z_ang", 4) - 0.05, "Z_ang @ 0.4", fontsize=7.5, color=TEXT, ha="center")
    ax.text(v("W_ang", 4), r("W_ang", 4) - 0.055, "W_ang @ 0.4", fontsize=7.5, color=TEXT, ha="center")
    ax.add_patch(plt.Rectangle((0, 0.975), 0.5, 0.03, fill=False, ec=TEXT2, lw=0.8, ls="--", zorder=5))
    ax.text(0.01, 0.945, "zoomed at right", fontsize=7, color=TEXT2)
    ax.set_xlim(0, 0.9); ax.set_ylim(0.2, 1.03)
    ax.set_xlabel("identity variation (1 - mean pairwise cos among variants)", fontsize=8, color=TEXT2)
    ax.set_ylabel("retained share (cos to anchor ≥ τ = 0.388)", fontsize=8, color=TEXT2)
    ax.set_title("All methods", fontsize=9, color=TEXT)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left", ncol=2)
    az.set_xlim(0, 0.5); az.set_ylim(0.975, 1.005)
    az.text(v("Wp_fine", 4), 1.0016, "Wp_fine @ 0.4", fontsize=7.5, color=TEXT, ha="center")
    az.text(v("Wp_coarse", 4), r("Wp_coarse", 4) - 0.0024, "Wp_coarse @ 0.4", fontsize=7.5, color=TEXT, ha="center")
    az.text(v("Wp_middle", 4) - 0.008, r("Wp_middle", 4) + 0.0003, "Wp_middle @ 0.4", fontsize=7.5, color=TEXT, ha="right")
    az.text(v("W_gauss", 4) - 0.01, r("W_gauss", 4) - 0.0024, "W_gauss @ 0.4", fontsize=7.5, color=TEXT, ha="center")
    az.text(v("W_ang", 2) - 0.01, r("W_ang", 2) - 0.0028, "W_ang @ 0.7", fontsize=7.5, color=TEXT, ha="right")
    az.annotate("Z_ang @ 0.95", (v("Z_ang", 0), r("Z_ang", 0)), (0.405, 0.9975), fontsize=7.5, color=TEXT,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.7))
    az.text(1 - SAFE[1], 1.0028, "W_ang_safe", fontsize=7.5, color=TEXT, ha="center")
    az.set_xlabel("identity variation", fontsize=8, color=TEXT2)
    az.set_title("Top band: retained share 0.975-1.0", fontsize=9, color=TEXT)
    fig.suptitle("Retention vs identity variation, full run (each line: c_min 0.95 → 0.4; up and right is better)",
                 fontsize=9.5, color=TEXT)
    plt.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


fig_pipeline(FIG / "pipeline.png")
fig_geometry(FIG / "geometry.png")
fig_tradeoff(FIG / "tradeoff.png")

ss = getSampleStyleSheet()
BLUE = colors.HexColor("#1f5fae")
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, textColor=BLUE, spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, textColor=BLUE, spaceBefore=8, spaceAfter=4)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.6, leading=13.4, spaceAfter=5)
BUL = ParagraphStyle("BUL", parent=B, leftIndent=12, bulletIndent=2, spaceAfter=2)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8.4, textColor=colors.HexColor("#555555"), leading=11)
CODE = ParagraphStyle("CODE", parent=ss["Code"], fontSize=7.6, leading=9.6, backColor=colors.HexColor("#f5f5f5"),
                      borderPadding=5, leftIndent=4, rightIndent=4, spaceBefore=3, spaceAfter=8)
TITLE = ParagraphStyle("T", parent=ss["Title"], fontSize=19, leading=23, textColor=colors.HexColor("#191919"))
SUB = ParagraphStyle("S", parent=B, alignment=1, textColor=colors.HexColor("#555555"))
TC = ParagraphStyle("TC", parent=B, fontSize=8, leading=10, spaceAfter=0)


def fx(t): return t.replace("w̄", "w<sub>avg</sub>")   # reportlab's base fonts lack the combining macron
def P(t): return Paragraph(fx(t), B)
def C(t): return Paragraph(fx(t), CAP)
def bullets(items): return [Paragraph(fx(t), BUL, bulletText="•") for t in items]
def code(t): return Preformatted(t.strip("\n").replace("w̄", "w_avg"), CODE)
def img(p, w):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(p)).getSize()
    return Image(str(p), width=w, height=w * ih / iw)


def table(rows, widths, header=True, font=8):
    data = [[Paragraph(fx(str(c)), TC) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef8"))]
    t.setStyle(TableStyle(st))
    return t


W = A4[0] - 3.6 * cm
s = []
s += [Paragraph("Identity-Preserving Variation in StyleGAN", TITLE),
      Paragraph("How the HCSD Project 12 notebook works: bringing IDperturb to the W space", SUB),
      Paragraph("Notebook: HCSD_P12_IDperturb_StyleGAN.ipynb (generated by build_notebook.py) · 7 December 2026", SUB),
      Spacer(1, 10)]

s += [Paragraph("1. What the notebook does", H1),
      P("The notebook asks one question from the project handout: <b>can the angular perturbation rule of IDperturb "
        "(Boutros, Caldeira, Chettaoui, Damer, CVPR 2026) create more within-identity variation in StyleGAN faces "
        "without losing the identity, and is it any better than plain Gaussian noise of the same size?</b>"),
      P("IDperturb perturbs the <i>identity embedding</i> that conditions a diffusion face generator. StyleGAN2-ADA "
        "has no identity input, so the notebook transfers the same sampling rule to StyleGAN's latent spaces "
        "(Z, W and W+). It then generates many variants of each face, measures with a face recognizer how much "
        "of the identity survives and how varied the variants are, and compares methods at matched strength."),
      P("Everything runs end to end in one Colab notebook on a single T4: a quick smoke test (16 anchors, 2 strengths, "
        "13 conditions, about 3 minutes for the main loop) and the full protocol (100 anchors, 5 strengths, "
        "31 conditions, 31,000 images, 40.7 minutes for the main loop).")]

s += [Paragraph("2. Background", H1),
      Paragraph("2.1 The IDperturb sampling rule", H2),
      P("In the official code (<font face='Courier'>sample.py</font>, <font face='Courier'>smooth_batch_vectors</font>) "
        "a unit identity embedding <i>v</i> is replaced by a random vector on a spherical cap around it:"),
      code("c  ~ Uniform(c_min, 1)            # cosine between old and new vector\n"
           "n  = random unit vector, n ⊥ v    # direction of the move\n"
           "v' = c·v + sqrt(1 - c²)·n         # new unit vector, cos(v, v') = c exactly"),
      P("<b>c_min</b> is the strength knob: 1 means no change, lower values allow larger angles. With "
        "<font face='Courier'>safe_min_cos</font> the paper's Eq. 6 raises c_min per identity to "
        "max<sub>j</sub> sqrt((1 + cos(v, v<sub>j</sub>)) / 2), i.e. the half-angle to the nearest other identity, so a "
        "perturbed embedding can never cross over to a neighbour. The repository's config uses c_min = 0.4 with the "
        "safe bound on."),
      Paragraph("2.2 StyleGAN latent spaces", H2),
      *bullets([
          "<b>Z</b> (512-d): Gaussian input noise. The mapping network normalises z first, so Z is effectively a "
          "hypersphere, which makes it the most literal home for an angular rule.",
          "<b>W</b> (512-d): output of the 8-layer mapping network; more disentangled. Not unit-norm and not centred, "
          "so the notebook works with the offset <b>d = w - w̄</b> from the average latent w̄ (the 'average face').",
          "<b>W+</b> (18 x 512): one w per synthesis layer. Layers 0-3 control coarse structure (pose, face shape), "
          "4-7 middle features (hair, eyes, expression), 8-17 fine detail (colour, texture).",
          "Truncation ψ = 0.7 pulls latents toward w̄ for image quality; per-layer noise is fixed "
          "(<font face='Courier'>noise_mode='const'</font>) so the only source of change is the latent perturbation.",
      ]),
      P("The transfer is exploratory: W is not an identity space, so 'angle in W' is not 'angle between identities'. "
        "Measuring identity with an independent face recognizer is what makes the comparison meaningful.")]

s += [KeepTogether([Paragraph("3. Pipeline overview", H1), img(FIG / "pipeline.png", W)]),
      C("Figure 1. Cell order in the notebook (numbers are notebook cell indices; text cells omitted). "
                "Each stage depends only on the ones before it, so cells can be run one at a time."),
      Spacer(1, 4),
      table([["Cell", "What it does", "Main outputs"],
             ["1", "Installs insightface + lpips, swaps CPU onnxruntime for onnxruntime-gpu, clones "
                   "NVlabs/stylegan2-ada-pytorch, downloads ffhq.pkl (FFHQ 1024)", "environment"],
             ["2", "Sets every experiment parameter from RUN_MODE ('quick' or 'full'); creates the output folder",
              "OUT"],
             ["3", "Loads the generator, face recognizer and LPIPS; logs versions", "G, fa, lp_net, env.json"],
             ["5", "Helper functions and the perturbation code, with a geometry self-test",
              "synth, embed, angular_perturb, ..."],
             ["7-8", "Builds anchor identities, calibrates the match threshold τ, computes Eq. 6 bounds, plots them",
              "calibration.json, calibration.png"],
             ["10", "Defines variants() for all 7 methods and the list of conditions", "CONDITIONS"],
             ["12", "Main experiment: generate, embed, score every variant; saves one file pair per condition",
              "var_*.parquet, grp_*.parquet"],
             ["14-15", "Aggregates with 95% bootstrap CIs over anchors; trade-off, inter-class and violin plots",
              "SUMMARY.csv, figs/*.png"],
             ["17", "Image grids per anchor and strength sweeps, regenerated from the same seeds", "grid_*.png"],
             ["19-20", "Picks the best admissible condition, paired W_ang vs W_gauss table; zips results",
              "results zip"]],
            [1.3 * cm, 10.2 * cm, W - 11.5 * cm])]

s += [PageBreak(), Paragraph("4. Walkthrough of the code", H1),
      Paragraph("4.1 Setup (cell 1)", H2),
      P("Two Colab-specific problems are handled here. Colab ships a CPU-only <font face='Courier'>onnxruntime</font>; "
        "because it owns the same Python module as <font face='Courier'>onnxruntime-gpu</font>, InsightFace silently "
        "falls back to the CPU. The cell uninstalls both and reinstalls only the GPU build (1.32, built for CUDA 13). "
        "The StyleGAN repository and the 380 MB checkpoint are only fetched if missing, so re-running is cheap."),
      Paragraph("4.2 Configuration (cell 2)", H2),
      table([["Parameter", "quick", "full", "Meaning"],
             ["N_ANCHORS", "16", "100", "identities that get perturbed"],
             ["K", "10", "10", "variants per anchor per condition"],
             ["C_MIN_LIST", "0.85, 0.55", "0.95, 0.85, 0.7, 0.55, 0.4", "strengths (lower = stronger)"],
             ["METHODS", "6", "6", "Z_ang, W_ang, W_gauss, Wp_coarse, Wp_middle, Wp_fine (+ W_ang_safe)"],
             ["N_CAL", "150", "500", "extra identities used only to set τ"],
             ["FMR", "1e-3", "1e-3", "false-match rate defining τ"],
             ["PSI", "0.7", "0.7", "truncation for anchors and calibration identities"],
             ["IMG_RES / DET_SIZE", "512 / 320", "512 / 320", "1024 px images are area-downsampled before detection"],
             ["USE_DRIVE", "False", "False", "True writes results to Google Drive so they survive a disconnect"]],
            [2.9 * cm, 2.0 * cm, 3.9 * cm, W - 8.8 * cm]),
      Spacer(1, 6),
      Paragraph("4.3 Loading the models (cell 3)", H2),
      code("from torch_utils.ops import bias_act, upfirdn2d\n"
           "bias_act._init = lambda: False      # custom CUDA kernels do not build on CUDA 13;\n"
           "upfirdn2d._init = lambda: False     # use the reference PyTorch ops (same outputs)\n"
           "G = legacy.load_network_pkl(f)['G_ema'].to(device).eval().requires_grad_(False)\n"
           "W_AVG = G.mapping.w_avg             # the average latent w̄\n"
           "fa = FaceAnalysis(name='buffalo_l', allowed_modules=['detection', 'recognition'],\n"
           "                  providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])\n"
           "lp_net = lpips.LPIPS(net='alex')"),
      P("Without the two <font face='Courier'>_init</font> overrides, StyleGAN tries to compile its fused kernels, fails on "
        "Colab's CUDA 13 toolchain, and retries on every call. The generator is the EMA copy "
        "(<font face='Courier'>G_ema</font>). InsightFace <b>buffalo_l</b> provides SCRFD face detection, 5-point "
        "alignment and an ArcFace R50 embedding (unit length, so a dot product is a cosine). Versions and the active "
        "ONNX providers are written to <font face='Courier'>env.json</font>; the cell warns if face recognition is on CPU.")]

s += [Paragraph("4.4 Utilities (cell 5)", H2),
      *bullets([
          "<font face='Courier'>z_from_seed(seed)</font>: the standard StyleGAN seed convention "
          "(numpy RandomState(seed).randn(512)), so anchor k is exactly the image any StyleGAN tool would make for seed k.",
          "<font face='Courier'>map_z(z)</font>: mapping network with ψ = 0.7; returns one 512-d w per input.",
          "<font face='Courier'>synth(ws)</font>: runs the synthesis network in batches of 8, area-downsamples "
          "1024 → 512 px, returns uint8 RGB images. <font face='Courier'>broadcast(w)</font> copies one w to all 18 layers.",
          "<font face='Courier'>embed(imgs)</font>: detects faces (BGR input), keeps the largest one, returns its "
          "ArcFace embedding; a missed detection is stored as NaN and later counted as 'not retained'.",
          "<font face='Courier'>to_lp / lpips_pairs</font>: resize to 256 px and compute LPIPS (AlexNet) "
          "perceptual distance in batches.",
          "<font face='Courier'>gen_for(*key)</font>: a torch random generator seeded from SHA-256 of the key, "
          "e.g. ('W', 0.55, 17). Every random draw is reproducible and independent of execution order.",
      ]),
      P("The core is <font face='Courier'>angular_perturb</font>, the IDperturb rule generalised to a vector that is "
        "not unit length (the length is kept):"),
      code("def angular_perturb(v, n, c_min, gen, c_max=1.0):\n"
           "    v = v.double(); r = v.norm(); u = v / r                    # length and direction\n"
           "    c = c_min + torch.rand(n, generator=gen) * (c_max - c_min)  # c ~ U(c_min, 1)\n"
           "    s = (1 - c**2).clamp_min(0).sqrt()\n"
           "    noise = torch.randn(n, v.numel(), generator=gen)\n"
           "    noise = F.normalize(noise - (noise @ u)[:, None] * u, dim=1)  # project out u: n ⊥ v\n"
           "    return (r * (c[:, None] * u + s[:, None] * noise)).float()   # |v'| = r, cos(v, v') = c"),
      P("<font face='Courier'>eq6_lower_bound(V, base_lb)</font> computes the Eq. 6 bound for every row of V against "
        "all other rows (cosine matrix, diagonal masked) and never goes below base_lb. A self-test at the end of the "
        "cell perturbs a random vector 2,000 times and asserts that the norm is unchanged and every cosine is in "
        "[c_min, 1]. On Colab it prints <i>cos range 0.6 1.0 mean 0.799</i>, matching the expected mean of U(0.6, 1)."),
      img(FIG / "geometry.png", W * 0.98),
      C("Figure 2. Left: W_ang rotates the offset d from the average latent onto a cap of half-angle "
                "arccos(c_min); the length r stays fixed. Right: for a rotation by cosine c, a fraction (1 - c)/2 of "
                "the squared step points back toward w̄ (derivation in Section 6). An isotropic Gaussian step of the "
                "same length puts only about 1/512 there. Dots mark the five c_min values used.")]

s += [Paragraph("4.5 Anchors and threshold calibration (cells 7-8)", H2),
      P("<font face='Courier'>collect_identities(seed0, n)</font> walks through seeds in chunks of 16, generates the "
        "faces, and keeps the first n whose image has a detected face (rejected seeds are logged; none were rejected "
        "in the quick run). It is called twice:"),
      *bullets([
          "<b>Anchors</b>: seeds from 0, giving Z_A, W_A, the anchor embeddings E_A and images. The offsets "
          "D_A = W_A - w̄ feed W_ang, and SAFE_C = eq6_lower_bound(D_A, 0.4) gives each anchor its safe c_min "
          "(quick run, 16 anchors: 0.76 to 0.83, mean 0.81).",
          "<b>Calibration</b>: a disjoint set from seed 100000 (500 identities in full mode). All pairs between "
          "different identities are impostor pairs (124,750 in full mode). <b>τ is the 99.9th percentile</b> of their "
          "cosines, i.e. the threshold at which only 1 in 1,000 different-person pairs would be accepted as a match. "
          "Full run: τ = 0.388 (quick run: 0.341 from 11,175 pairs).",
      ]),
      P("Calibrating on separate identities keeps the threshold independent of the anchors being tested. Cell 8 "
        "plots the impostor distribution with τ and the histogram of per-anchor Eq. 6 bounds.")]

s += [Paragraph("4.6 The seven perturbation methods (cell 10)", H2),
      code("def variants(method, c, a):\n"
           "    wa = W_A[a]\n"
           "    if method == 'Z_ang':                                     # rotate z, then map\n"
           "        w = map_z(angular_perturb(Z_A[a], K, c, gen_for('Z', c, a)))\n"
           "        return broadcast(w), (w - wa).norm(dim=1)\n"
           "    if method == 'W_ang_safe':                                # per-anchor Eq. 6 bound\n"
           "        w_ang = WAVG + angular_perturb(D_A[a], K, float(SAFE_C[a]), gen_for('W_safe', a))\n"
           "    else:                                                     # rotate d = w - w̄\n"
           "        w_ang = WAVG + angular_perturb(D_A[a], K, c, gen_for('W', c, a))\n"
           "    delta = w_ang - wa\n"
           "    if method == 'W_gauss':                                   # same |Δ|, random direction\n"
           "        eps = F.normalize(torch.randn(K, W_DIM, generator=gen_for('gauss', c, a)), dim=1)\n"
           "        w = wa + delta.norm(dim=1, keepdim=True) * eps\n"
           "        return broadcast(w), (w - wa).norm(dim=1)\n"
           "    if method.startswith('Wp_'):                              # W+: only some layers change\n"
           "        ws = wa[None, None].repeat(K, NUM_WS, 1).clone()\n"
           "        ws[:, list(LAYER_GROUPS[method[3:]])] = w_ang[:, None]\n"
           "        return ws, delta.norm(dim=1)\n"
           "    return broadcast(w_ang), delta.norm(dim=1)                # plain W_ang"),
      table([["Method", "What changes", "Why it is in the study"],
             ["Z_ang", "IDperturb rule on z (norm kept), then mapping + truncation",
              "most literal transfer: Z is a sphere like the embedding space"],
             ["W_ang", "IDperturb rule on d = w - w̄, length of d kept (pure rotation)", "the proposed method"],
             ["W_gauss", "w + |Δ|·ε, ε a random unit vector, |Δ| copied from the paired W_ang sample",
              "control: same step size, no angular structure"],
             ["Wp_coarse / middle / fine", "the same W_ang sample, written only into W+ layers 0-3 / 4-7 / 8-17",
              "which layers carry identity vs. nuisance variation"],
             ["W_ang_safe", "W_ang with c_min raised to each anchor's Eq. 6 bound", "the paper's safety mechanism"]],
            [3.2 * cm, 7.2 * cm, W - 10.4 * cm]),
      Spacer(1, 4),
      P("<b>Pairing.</b> W_ang, W_gauss and the three Wp_* methods use the same generator key ('W', c, a), so for a "
        "given anchor and strength they share the exact same angular samples, and W_gauss reproduces each sample's "
        "step length exactly. Differences between them are therefore due to direction or layer placement, not luck "
        "or step size. The cell builds 6 methods x 5 strengths + W_ang_safe = <b>31 conditions</b>.")]

s += [Paragraph("4.7 Main experiment (cell 12)", H2),
      P("<font face='Courier'>run_condition(m, c)</font> processes anchors in chunks of 8 (80 images per synthesis "
        "call). For every variant it records:"),
      *bullets([
          "<b>detected</b> and <b>cos_anchor</b>: whether a face was found, and its ArcFace cosine to its own anchor.",
          "<b>max_cos_other</b> and <b>rank1</b>: the highest cosine to any <i>other</i> anchor, and whether the own "
          "anchor is the nearest of all 100 (identification test).",
          "<b>lpips_anchor</b>: perceptual distance to the anchor image; <b>latent_disp</b>: |Δw|.",
          "Per anchor and condition: <b>intra_cos</b>, the mean pairwise cosine among the 10 variants (lower = the "
          "variants look like more different people), and <b>intra_lpips</b>, mean pairwise LPIPS (45 pairs).",
      ]),
      P("Each finished condition is written to <font face='Courier'>var_{m}_{c}.parquet</font> (per image) and "
        "<font face='Courier'>grp_{m}_{c}.parquet</font> (per anchor). On a re-run, conditions whose files exist are "
        "skipped, so an interrupted run resumes where it stopped as long as the files still exist. After each condition "
        "the loop prints detection rate, mean cosine, retained share, intra_cos and an ETA. On the T4 one condition "
        "(1,000 images) takes about 79 s.")]

s += [Paragraph("4.8 Aggregation, plots and summary (cells 14-20)", H2),
      *bullets([
          "A variant is <b>retained</b> if a face was detected and cos_anchor ≥ τ; <b>margin</b> = cos_anchor - "
          "max_cos_other.",
          "Metrics are averaged per anchor first, then over anchors. 95% confidence intervals come from 1,000 "
          "bootstrap resamples of the anchors (anchors are the independent units; the 10 variants of one anchor are not).",
          "SUMMARY.csv holds one row per condition: retention share, mean cos, identity variation (1 - intra_cos), "
          "intra LPIPS, LPIPS to anchor, rank-1, margin, latent displacement, with CIs.",
          "Plots: retention vs strength, retention vs identity variation and vs LPIPS (the trade-off), rank-1 and "
          "margin (inter-class separation), cos vs displacement, and a violin plot of cos_anchor at the middle strength.",
          "Grids: for anchors 0-2, six variants per method at the middle strength with their cosine to the anchor as "
          "caption, plus strength sweeps for W_ang, W_gauss and Z_ang. They are regenerated from the same keys, so they "
          "show exactly the samples that were scored.",
          "Summary cell: among conditions with ≥ 95% retention and ≥ 99% rank-1, reports the one with the highest "
          "identity variation, and a paired W_ang vs W_gauss table (same anchors, same step sizes). The last cell zips "
          "the output folder and offers it as a download.",
      ])]

s += [Paragraph("5. Metric reference", H1),
      table([["Metric", "Definition", "Good direction"],
             ["τ", "99.9th percentile of impostor cosines (FMR 1e-3) on 500 disjoint identities", "fixed threshold"],
             ["Retention share", "fraction of variants with a detected face and cos(variant, anchor) ≥ τ", "high"],
             ["cos_anchor", "mean ArcFace cosine to the anchor (detected faces)", "high = closer identity"],
             ["Identity variation", "1 - mean pairwise cosine among an anchor's variants", "high = more diverse"],
             ["Intra LPIPS", "mean pairwise LPIPS among variants (appearance change)", "high = more diverse"],
             ["Rank-1", "own anchor is the nearest of all anchors", "high"],
             ["Margin", "cos to own anchor minus best cos to any other anchor", "high = better separated"],
             ["Latent displacement", "|w' - w| (Euclidean, in W)", "context for matching step sizes"]],
            [3.3 * cm, 9.4 * cm, W - 12.7 * cm]),
      P("The goal is to sit high on <i>both</i> retention and identity variation; a method that only scores well on one of them "
        "is either doing nothing or changing the person.")]

s += [Paragraph("6. Design decisions and why", H1),
      *bullets([
          "<b>Rotate the offset from w̄, not w itself.</b> w is far from the origin, so rotating it about the origin would "
          "mostly be a change of 'distance from the average face'. Centring on w̄ makes the angle meaningful and keeps the "
          "offset length (how distinctive the face is) fixed.",
          "<b>Matched-norm Gaussian control.</b> Any perturbation changes identity more as it gets larger. Copying |Δ| "
          "per sample isolates the effect of direction, which is the only thing the angular rule adds.",
          "<b>Why the two can differ at all.</b> For a rotation by cosine c, Δ = r((c - 1)u + sqrt(1 - c²)n), so "
          "|Δ|² = 2r²(1 - c) and the share of |Δ|² along -u (toward w̄) is (1 - c)/2: 2.5% at c = 0.95, 30% at c = 0.4. "
          "A random direction in 512-d puts about 1/512 there. W_ang therefore systematically moves faces toward the "
          "average face; this is a hypothesis for the results below, not something the notebook tests directly.",
          "<b>Determinism.</b> Seeds, SHA-256-keyed generators, fixed synthesis noise and fixed truncation mean every image "
          "can be regenerated; this is how the grids reuse the scored samples.",
          "<b>Detection failures count as failures.</b> A variant that no longer looks like a face is not 'identity "
          "preserved'; the detection rate is reported separately (it was 100% in every condition).",
          "<b>512 px and det_size 320.</b> ArcFace works on 112 px aligned crops, so a 512 px downsample still gives "
          "far more pixels than it uses, and it makes the full run feasible on a T4.",
      ])]

s += [PageBreak(), Paragraph("7. Results of the full run", H1),
      P("<b>Status.</b> The full run completed all 31 conditions (31,000 images, 40.7 minutes). The Colab runtime was "
        "then reclaimed after an idle period, which deleted the parquet files before the aggregation cells ran. The "
        "numbers below are therefore taken from the main loop's progress log, which survived in the notebook. They are "
        "condition means over 100 anchors x 10 variants, <b>without confidence intervals</b>; the SUMMARY table, CIs, "
        "plots and grids need one re-run of cells 12-20."),
      img(FIG / "tradeoff.png", W),
      C("Figure 3. Each line is one method from weak (c_min 0.95, left) to strong (c_min 0.4). Up and to the "
                "right is better: more varied variants that still match the anchor. Values from the full-run "
                "progress log (no CIs); the same numbers are in Table 1.")]

hdr = ["c_min"] + list(LOG)
rows = [hdr]
for i, c in enumerate(C_LIST):
    rows.append([str(c)] + [f"{LOG[m][i][0]:.3f} / {LOG[m][i][1]:.3f}" for m in LOG])
rows.append(["safe", f"W_ang_safe (c_min = per-anchor Eq. 6 bound): {SAFE[0]:.3f} / {SAFE[1]:.3f}", "", "", "", "", ""])
t = table(rows, [1.2 * cm] + [(W - 1.2 * cm) / 6] * 6)
t.setStyle(TableStyle([("SPAN", (1, len(rows) - 1), (-1, len(rows) - 1))]))
s += [KeepTogether([C("Table 1. Retained share / mean pairwise cosine among variants "
                              "(lower cosine = more identity variation). τ = 0.388, detection rate 1.000 everywhere."),
                    t])]

rows = [["c_min"] + list(COS_ANCHOR)]
for i, c in enumerate(C_LIST):
    rows.append([str(c)] + [f"{COS_ANCHOR[m][i]:.3f}" for m in COS_ANCHOR])
s += [Spacer(1, 6),
      KeepTogether([C("Table 2. Mean ArcFace cosine between variant and anchor. W_ang_safe: "
                              f"{SAFE[2]:.3f}."),
                    table(rows, [1.2 * cm] + [(W - 1.2 * cm) / 6] * 6)])]

s += [Paragraph("7.1 Reading the results", H2),
      *bullets([
          "<b>Z_ang destroys identity quickly.</b> Already at c_min 0.85 only 78% of variants still match, and at 0.4 only "
          "27%. A small angle in Z becomes a large, entangled change after the mapping network.",
          "<b>W_ang vs W_gauss at the same step size:</b> at c_min 0.95 and 0.85 the two are practically identical (100% "
          "retained, cosines within 0.006). From 0.7 on, W_ang gives a little more variation but keeps clearly fewer "
          "matches (0.4: 79.0% vs 98.1% retained, cosine among variants 0.485 vs 0.547), and a stronger Gaussian setting "
          "beats it on both axes: W_gauss at 0.4 (98.1%, 0.547) beats W_ang at 0.55 (90.3%, 0.562) on both, and "
          "W_gauss at 0.55 (99.4%, 0.613) beats W_ang at 0.7 (98.7%, 0.666). <b>In W, the angular rule is not an "
          "improvement over matched Gaussian noise; it is a negative result for the direct transfer.</b> The pull "
          "toward w̄ (Section 6) is a plausible cause, since moving toward the average face erodes what makes an identity "
          "distinctive.",
          "<b>Layer placement matters more than the sampling rule.</b> The W+ variants keep almost every match (≥ 98.8%) "
          "but add less variation. The middle layers (4-7) give the best balance (0.4: 98.8% retained, cosine 0.724). "
          "Fine layers keep every match while changing appearance, consistent with the usual StyleGAN picture (coarse = pose "
          "and shape, fine = colour and texture); the image grids from the re-run are needed to confirm it visually.",
          "<b>The Eq. 6 bound behaves as intended.</b> W_ang_safe keeps 100% of matches with variation similar to "
          "W_ang at c_min 0.85, because the bound computed between anchor offsets in W lands around c_min 0.8 "
          "(0.76-0.83 in the quick run).",
          "Among conditions with ≥ 95% retained, the highest identity variation in this log is W_gauss at 0.4 (0.453), "
          "then Z_ang at 0.95 (0.382) and W_ang at 0.7 (0.334). Rank-1 is not in the log, so the summary cell's full "
          "rule (also ≥ 99% rank-1) and the CIs need the re-run.",
      ])]

s += [Paragraph("8. Running it on Colab", H1),
      *bullets([
          "Open the notebook, set Runtime → Change runtime type → T4 GPU, and run the cells <b>one at a time</b> from top "
          "to bottom (Shift+Enter). On a notebook shared from another account, Colab refused 'Run all' with an error; "
          "running cells individually works.",
          "Start with RUN_MODE = 'quick' (main loop about 3 minutes) to check the environment: cell 3 must list "
          "CUDAExecutionProvider, and cell 5 must print 'angular_perturb ok'. Then set RUN_MODE = 'full' in cell 2 and run "
          "cells 2 to 20 again.",
          "<b>Keep the results.</b> Everything is written under /content, which disappears when Colab reclaims the runtime "
          "(after roughly 90 minutes idle, or if the laptop sleeps). Either set USE_DRIVE = True in cell 2 (asks for "
          "Google Drive access once), or queue cells 12-20 back to back and download the zip from cell 20 right away.",
          "Timings on a T4: model loading about 25 s, full calibration about a minute, about 79 s per condition, "
          "40.7 minutes for all 31 conditions.",
          "If the GPU cannot be allocated ('No backend with GPU available'), wait and retry or pick another GPU type; "
          "the code does not depend on the GPU model.",
      ])]

s += [Paragraph("9. Limitations", H1),
      *bullets([
          "One face recognizer (ArcFace via buffalo_l) is used both to set τ and to score retention; a second, "
          "independent recognizer would make the retention claims stronger.",
          "Identity variation is measured with the same embedding; LPIPS gives a model-independent view of appearance "
          "change, but no face image quality assessment (FIQA) is computed (optional in the handout).",
          "Anchors and calibration identities are StyleGAN faces at ψ = 0.7, which are less diverse than real faces, so "
          "τ may differ from a threshold set on real data.",
          "The Eq. 6 bound is computed between anchor offsets in W, a proxy for the paper's identity-embedding version.",
          "The result table above has no confidence intervals until cells 12-20 are re-run.",
      ])]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawString(1.8 * cm, 1.1 * cm, "HCSD Project 12 · IDperturb in StyleGAN W space · code explainer")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"{doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                        bottomMargin=1.7 * cm, title="HCSD P12: how the IDperturb-StyleGAN notebook works",
                        author="HCSD Project 12")
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print(OUT)
