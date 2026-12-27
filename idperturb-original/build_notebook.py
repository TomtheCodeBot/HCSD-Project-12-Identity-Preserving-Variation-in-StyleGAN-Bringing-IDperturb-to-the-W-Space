"""Builds HCSD_P12_IDperturb_original.ipynb: the official IDperturb sampler (fdbtrs/IDperturb) on Colab."""
import json
import sys
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# HCSD Project 12: IDperturb, original method (Boutros et al., CVPR 2026)

This notebook runs the official IDperturb sampling code ([fdbtrs/IDperturb](https://github.com/fdbtrs/IDperturb), pinned commit) with the released pretrained model, then measures what the angular perturbation does to identity and variation.

**Method.** An identity-conditioned latent diffusion model generates a face from a unit identity embedding $v$. Instead of conditioning every sample of an identity on the same $v$, IDperturb draws for each sample
$$c \sim U(c_{min}, 1),\qquad n \perp v,\ \lVert n\rVert = 1,\qquad v' = c\,v + \sqrt{1-c^2}\,n,$$
so $v'$ lies on a spherical cap of angle $\arccos c_{min}$ around $v$ (`smooth_batch_vectors`). With `safe_min_cos`, $c_{min}$ is raised per identity to Eq. 6, $\max_{j\neq i}\sqrt{(1+\cos(v_i,v_j))/2}$: the cap never reaches the half-angle to the nearest other identity. The diffusion model is unchanged.

**Model.** The CASIA-WebFace LDM from the IDperturb README (UIFace weights `ema_averaged_model_250000.ckpt`, config `unet_cond_ca_cpd25_uncond20`), its 10k synthetic reference embeddings, and the IDiff-Face VQ decoder. DDIM 50 steps, `cfg_scale = 1.0`, as in `configs/sample_ddim_config.yaml`. Output 128 px, resized to 112 px like the official script.

**Conditions** (same identities, same initial noise and same random draws $s$, $n$ across conditions, so differences come only from the conditioning):

| Condition | Conditioning |
|---|---|
| `baseline` | fixed $v$ for all samples (no IDperturb; plain identity-conditioned sampling) |
| `cmin0.9` … `cmin0.4` | IDperturb with a fixed $c_{min}$ |
| `cmin0.4_safe` | IDperturb with $c_{min} = \max(0.4, \text{Eq. 6})$ (the official default config) |
| `noise` | official `nosie_injection` option: $v' = \mathrm{normalize}(v + \varepsilon)$, $\varepsilon \sim \mathcal N(0, I)$ |

**Evaluation** with an independent recognizer (ArcFace R50, InsightFace `buffalo_l` `w600k_r50`, run through ONNX Runtime on the already aligned 112 px crops):
genuine and impostor cosine distributions, EER, FNMR at a fixed threshold $\tau$ (FMR $10^{-3}$ on the baseline impostors), Fisher discriminant ratio, retention (cosine to the identity's baseline centroid), intra-class LPIPS as visual variation, 95% bootstrap CIs over identities.

**Not reproduced here:** the paper's main result, training a face recognition model on 10k identities × 50 images and testing on LFW/AgeDB/CFP/IJB. That needs days of GPU time; this notebook measures the generated data directly.

Run the cells **one at a time** (Shift+Enter) on a **T4 GPU** runtime. Start with `RUN_MODE = 'quick'`.
""")

md("## 1. Setup")

code(r"""
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
!pip -q install omegaconf einops lpips onnxruntime-gpu gdown
REPO_COMMIT = 'e236a4fa87b1fce45dfe1d697c0e7f21e4110f5a'
![ -d /content/IDperturb ] || (git clone -q https://github.com/fdbtrs/IDperturb.git /content/IDperturb && git -C /content/IDperturb checkout -q {REPO_COMMIT})

import os, gdown
W = '/content/weights'; os.makedirs(W, exist_ok=True)
for fid, name in [('16cl4Z7bc1ydQ0yweiam4P2ZBfUiXAFfF', 'ema_averaged_model_250000.ckpt'),   # UIFace / CASIA LDM
                  ('1sRIBJGyRWFtdLIjwpZfmAFMzxNiD15un', 'embeddings_reference.npy'),         # 10k reference identities
                  ('12TkjjU9Hy6s4wwxd4L4Jnl3HxwsBJ96F', 'first_stage_decoder_state_dict.pt')]: # IDiff-Face VQ decoder
    if not os.path.exists(f'{W}/{name}'):
        gdown.download(id=fid, output=f'{W}/{name}', quiet=True)
![ -f /content/weights/w600k_r50.onnx ] || (wget -q -O /tmp/buffalo_l.zip https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip && unzip -q -o /tmp/buffalo_l.zip w600k_r50.onnx -d /content/weights)
!ls -la /content/weights
""")

code(r"""
RUN_MODE = 'quick'          # 'quick' = smoke test, 'full' = protocol scale

FULL = RUN_MODE == 'full'
N_IDS = 100 if FULL else 8   # first N reference identities (the official script also takes contexts[:n])
K     = 20 if FULL else 8    # images per identity per condition
CONDITIONS = {
    'baseline':     dict(fixed=True),
    'cmin0.9':      dict(min_cos=0.9),
    'cmin0.7':      dict(min_cos=0.7),
    'cmin0.55':     dict(min_cos=0.55),
    'cmin0.4':      dict(min_cos=0.4),
    'cmin0.4_safe': dict(min_cos=0.4, safe=True),
    'noise':        dict(noise=True),
}
if not FULL:
    CONDITIONS = {k: CONDITIONS[k] for k in ['baseline', 'cmin0.7', 'cmin0.4_safe', 'noise']}
CFG_SCALE, DDIM_STEPS = 1.0, 50
SEED  = 1205                 # official sampling seed
FMR   = 1e-3
GRID_IDS, GRID_K = [0, 1, 2, 3], 6
USE_DRIVE = True             # Colab deletes /content when it reclaims an idle runtime

OUT = f'/content/idperturb_{RUN_MODE}'
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = f'/content/drive/MyDrive/hcsd_p12_idperturb_{RUN_MODE}'
os.makedirs(f'{OUT}/samples', exist_ok=True); os.makedirs(f'{OUT}/figs', exist_ok=True)
print(OUT)
""")

md(r"""
## 2. Load the official model and code

`sample.py` needs PyTorch Lightning 1.5 and Hydra only for multi-GPU orchestration. The notebook imports the model classes directly and takes `smooth_batch_vectors` and `compute_lb_eq6_single` verbatim from the cloned `sample.py`, so the perturbation is exactly the official code. Two fixes are needed because the released code does not run as published: the model config has a training-only key the UNet does not accept, and the cross-attention block returns attention maps the UNet does not unpack.
""")

code(r"""
import sys, ast, textwrap, types, json, time, io, contextlib
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from omegaconf import OmegaConf

REPO = '/content/IDperturb'; sys.path.insert(0, REPO)
# utils/helpers.py imports pytorch_lightning only for a rank-zero logging decorator
pl = types.ModuleType('pytorch_lightning'); pl.utilities = types.ModuleType('pytorch_lightning.utilities')
pl.utilities.rank_zero_only = lambda f: f
sys.modules.setdefault('pytorch_lightning', pl); sys.modules.setdefault('pytorch_lightning.utilities', pl.utilities)
from models.diffusion.unet import ConditionalUNet
from diffusion.ddpm import DenoisingDiffusionProbabilisticModel
from models.autoencoder.vqgan import VQDecoderInterface
import models.diffusion.nn as ldm_nn
# in the released code the cross-attention block returns (x, self_attn_map, cross_attn_map) but the UNet expects x
_ca_forward = ldm_nn.SpatialEmbeddingCrossAttentionBlock.forward
ldm_nn.SpatialEmbeddingCrossAttentionBlock.forward = lambda self, x, c, *a, **k: _ca_forward(self, x, c, *a, **k)[0]

device = torch.device('cuda')
t0 = time.time()
unet_cfg = OmegaConf.to_container(OmegaConf.load(f'{REPO}/configs/model/unet_cond_ca_cpd25_uncond20.yaml'))
unet_cfg.pop('_target_')
unet_cfg.pop('unconditioned_probability')   # training-only key the released ConditionalUNet does not accept
unet = ConditionalUNet(**unet_cfg)
sd = torch.load(f'{W}/ema_averaged_model_250000.ckpt', map_location='cpu', weights_only=True)
sd = {k.replace('eps_model.', '').replace('module.', ''): v for k, v in sd.items()}   # as in sample.py
missing, unexpected = unet.load_state_dict(sd, strict=False)                          # sample.py uses strict=False
assert not missing, missing
print('unexpected keys ignored:', unexpected)
ddpm = DenoisingDiffusionProbabilisticModel(eps_model=unet).to(device).eval()         # linear schedule, T = 1000
decoder = VQDecoderInterface(f'{REPO}/models/autoencoder/first_stage_config.yaml',
                             f'{W}/first_stage_decoder_state_dict.pt').to(device).eval()
LATENT = (3, 32, 32)

src = open(f'{REPO}/sample.py').read()
sampler_cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef))
official = {'torch': torch, 'F': F}
for fn in sampler_cls.body:
    if isinstance(fn, ast.FunctionDef) and fn.name in ('smooth_batch_vectors', 'compute_lb_eq6_single'):
        exec(textwrap.dedent(' ' * fn.col_offset + ast.get_source_segment(src, fn)), official)
smooth_batch_vectors = lambda *a, **k: official['smooth_batch_vectors'](None, *a, **k)
compute_lb_eq6_single = lambda *a, **k: official['compute_lb_eq6_single'](None, *a, **k)

CTX = torch.from_numpy(np.load(f'{W}/embeddings_reference.npy')).float()   # (10000, 512), unit norm

import onnxruntime as ort
ort.preload_dlls()
arcface = ort.InferenceSession(f'{W}/w600k_r50.onnx', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
import lpips
lp_net = lpips.LPIPS(net='alex', verbose=False).to(device).eval()

env = dict(repo_commit=REPO_COMMIT, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
           ort_providers=arcface.get_providers(), n_ids=N_IDS, k=K, conditions=CONDITIONS,
           cfg_scale=CFG_SCALE, ddim_steps=DDIM_STEPS, seed=SEED, unet_params=sum(p.numel() for p in unet.parameters()))
json.dump(env, open(f'{OUT}/env.json', 'w'), indent=1)
print(json.dumps(env, indent=1)); print(f'loaded in {time.time() - t0:.0f}s')
""")

md(r"""
## 3. The perturbation itself

Checks on the official functions before generating anything: the achieved cosine $\cos(v', v)$ should be uniform on $[c_{min}, 1]$, and the Eq. 6 bound shows how far the official default (`min_cos = 0.4`, `safe_min_cos = True`) actually lets samples move.
""")

code(r"""
import matplotlib.pyplot as plt
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25,
                     'axes.axisbelow': True, 'figure.dpi': 110})
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']
COLOR = {c: ('#7a7a7a' if c == 'baseline' else SERIES[i - 1]) for i, c in enumerate(['baseline', 'cmin0.9', 'cmin0.7',
         'cmin0.55', 'cmin0.4', 'cmin0.4_safe', 'noise'])}

torch.manual_seed(0)
v = CTX[:1].repeat(20000, 1)
for name, kw in [('min_cos=0.4', dict(min_cos=0.4)), ('noise', dict(nosie_injection=True))]:
    cos = (smooth_batch_vectors(v.clone(), max_cos=1.0, batch_size=len(v), **kw) * v).sum(1)
    print(f'{name:12s} cos(v\', v): min {cos.min():.3f}  mean {cos.mean():.3f}  max {cos.max():.3f}')

sims = CTX.to(device) @ CTX.to(device).T
sims.fill_diagonal_(-1)
eq6_all = torch.sqrt((1 + sims.max(1).values.clamp(-1, 1)) / 2).cpu()
eq6 = torch.tensor([compute_lb_eq6_single(CTX[i], CTX, base_lb=0.4) for i in range(N_IDS)])
assert torch.allclose(eq6, eq6_all[:N_IDS].clamp(min=0.4), atol=1e-4)
del sims
print(f'Eq.6 c_min over all 10k identities: median {eq6_all.median():.3f}, 5-95% [{eq6_all.quantile(.05):.3f}, '
      f'{eq6_all.quantile(.95):.3f}]; above 0.4 for {(eq6_all > 0.4).float().mean():.1%}')

fig, ax = plt.subplots(figsize=(6, 2.6))
ax.hist(eq6_all.numpy(), bins=np.linspace(0.35, 1, 131), color=COLOR['cmin0.4_safe'])
ax.axvline(0.4, color='#444', lw=1, ls='--'); ax.text(0.41, ax.get_ylim()[1] * 0.9, 'base min_cos 0.4', fontsize=8)
ax.set(xlim=(0.35, 1), xlabel='effective c_min = Eq. 6 bound', ylabel='identities',
       title='Per-identity c_min under safe_min_cos (10k identities)')
fig.tight_layout(); fig.savefig(f'{OUT}/figs/eq6_cmin.png', dpi=150); plt.show()
""")

md(r"""
## 4. Generate

One batch of `K` images per identity and condition, each image with its own perturbed embedding (as in `sample.py`). Results go to `OUT/samples/<condition>/<id>.npz` as they are produced; rerunning the cell skips what exists, so a lost runtime only costs the unfinished identity.
""")

code(r"""
def perturbed_contexts(i, cond):
    v = CTX[i]
    if cond.get('fixed'):
        return v.repeat(K, 1), 1.0
    min_cos = compute_lb_eq6_single(v, CTX, base_lb=cond['min_cos']) if cond.get('safe') else cond.get('min_cos', 0.0)
    torch.manual_seed(SEED + i)   # same s and n for every condition of identity i
    ctx = smooth_batch_vectors(v.repeat(K, 1), min_cos=min_cos, max_cos=1.0, batch_size=K,
                               nosie_injection=cond.get('noise', False))
    return ctx, min_cos

@torch.no_grad()
def generate(ctx, i):
    g = torch.Generator(device=device).manual_seed(SEED + i)   # same initial noise for every condition
    x_T = torch.randn(K, *LATENT, generator=g, device=device)
    with contextlib.redirect_stdout(io.StringIO()):            # sample_ddim prints on every call
        lat = ddpm.sample_ddim(K, LATENT, x_T=x_T, context=ctx.to(device), cfg_scale=CFG_SCALE, ddim_step=DDIM_STEPS)
    img = ((decoder(lat).clamp(-1, 1) + 1) / 2)                # denormalize_to_zero_to_one
    img = F.interpolate(img, size=[112, 112], mode='bilinear')  # as in sample.py
    return (img * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

for cname, cond in CONDITIONS.items():
    os.makedirs(f'{OUT}/samples/{cname}', exist_ok=True)
    t0, done = time.time(), 0
    for i in range(N_IDS):
        path = f'{OUT}/samples/{cname}/{i:05d}.npz'
        if os.path.exists(path):
            continue
        ctx, min_cos = perturbed_contexts(i, cond)
        np.savez(path, imgs=generate(ctx, i), ctx_cos=(ctx @ CTX[i]).numpy(), min_cos=min_cos)
        done += 1
    print(f'{cname:13s} {done:4d} identities generated in {time.time() - t0:5.0f}s')
""")

md("## 5. Embed and measure")

code(r"""
def load(cname):
    z = [np.load(f'{OUT}/samples/{cname}/{i:05d}.npz') for i in range(N_IDS)]
    return np.stack([d['imgs'] for d in z]), np.stack([d['ctx_cos'] for d in z]), np.array([float(d['min_cos']) for d in z])

def embed(imgs):                                    # (N, K, 112, 112, 3) uint8 RGB -> (N, K, 512) unit
    x = imgs.reshape(-1, 112, 112, 3).astype(np.float32).transpose(0, 3, 1, 2)
    x = (x - 127.5) / 127.5                          # buffalo_l recognition preprocessing (RGB)
    e = np.concatenate([arcface.run(None, {arcface.get_inputs()[0].name: x[j:j + 128]})[0] for j in range(0, len(x), 128)])
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    return e.reshape(imgs.shape[0], imgs.shape[1], -1)

@torch.no_grad()
def intra_lpips(imgs):                              # K pairs (j, j+1 mod K) per identity -> (N,)
    t = torch.from_numpy(imgs).to(device).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
    return np.array([lp_net(x, x.roll(1, 0)).mean().item() for x in t])

def pair_scores(E):
    N, K_, _ = E.shape
    S = E.reshape(N * K_, -1) @ E.reshape(N * K_, -1).T
    ids = np.repeat(np.arange(N), K_)
    same, upper = ids[:, None] == ids[None, :], np.triu(np.ones_like(S, dtype=bool), 1)
    gen_by_id = np.stack([S[i * K_:(i + 1) * K_, i * K_:(i + 1) * K_][np.triu_indices(K_, 1)] for i in range(N)])
    return gen_by_id, S[~same & upper]

def eer(gen, imp):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(gen)), np.zeros(len(imp))], np.r_[gen, imp])
    j = np.argmin(np.abs(fpr - (1 - tpr)))
    return (fpr[j] + 1 - tpr[j]) / 2

def boot_ci(per_id, n=2000, rng=np.random.default_rng(0)):
    m = per_id[rng.integers(0, len(per_id), (n, len(per_id)))].mean(1)
    return np.percentile(m, [2.5, 97.5])

DATA = {}
for cname in CONDITIONS:
    imgs, ctx_cos, min_cos = load(cname)
    E = embed(imgs)
    gen_by_id, imp = pair_scores(E)
    DATA[cname] = dict(imgs=imgs, E=E, ctx_cos=ctx_cos, min_cos=min_cos, gen_by_id=gen_by_id, imp=imp,
                       lpips=intra_lpips(imgs))

TAU = np.quantile(DATA['baseline']['imp'], 1 - FMR)
base_sum = DATA['baseline']['E'].sum(1, keepdims=True)
rows = []
for cname, d in DATA.items():
    gen, imp = d['gen_by_id'].ravel(), d['imp']
    ref = base_sum - d['E'] if cname == 'baseline' else base_sum   # leave-one-out centroid for baseline images
    ret = (d['E'] * ref).sum(-1) / np.linalg.norm(ref, axis=-1)
    r = dict(condition=cname, eff_cmin=d['min_cos'].mean(), ctx_cos=d['ctx_cos'].mean(),
             gen_cos=gen.mean(), imp_cos=imp.mean(), EER=eer(gen, imp), FNMR_at_tau=(gen < TAU).mean(),
             FDR=(gen.mean() - imp.mean()) ** 2 / (gen.var() + imp.var()),
             ret_cos=ret.mean(), ret_share=(ret >= TAU).mean(), intra_lpips=d['lpips'].mean())
    for key, per_id in [('gen_cos', d['gen_by_id'].mean(1)), ('ret_cos', ret.mean(1)), ('intra_lpips', d['lpips'])]:
        r[f'{key}_lo'], r[f'{key}_hi'] = boot_ci(per_id)
    rows.append(r)
SUMMARY = pd.DataFrame(rows).set_index('condition')
SUMMARY.to_csv(f'{OUT}/SUMMARY.csv')
json.dump(dict(tau=float(TAU), fmr=FMR, calibrated_on='baseline impostor pairs', n_imp=int(len(DATA['baseline']['imp']))),
          open(f'{OUT}/threshold.json', 'w'), indent=1)
print(f'tau = {TAU:.3f} (FMR {FMR:g} on {len(DATA["baseline"]["imp"]):,} baseline impostor pairs)')
cols = ['eff_cmin', 'ctx_cos', 'gen_cos', 'imp_cos', 'EER', 'FNMR_at_tau', 'FDR', 'ret_cos', 'ret_share', 'intra_lpips']
SUMMARY[cols].round(3)
""")

md("## 6. Figures")

code(r"""
conds = list(CONDITIONS)
for i in GRID_IDS:
    fig, axes = plt.subplots(len(conds), GRID_K, figsize=(GRID_K * 1.1, len(conds) * 1.15))
    for r, cname in enumerate(conds):
        for c in range(GRID_K):
            ax = axes[r, c]; ax.imshow(DATA[cname]['imgs'][i, c]); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values(): s.set_visible(False)
        axes[r, 0].set_ylabel(cname, rotation=0, ha='right', va='center', fontsize=8)
    fig.suptitle(f'Identity {i}: same initial noise per column, conditioning varies by row', fontsize=9)
    fig.tight_layout(); fig.savefig(f'{OUT}/figs/grid_id{i}.png', dpi=150); plt.show()
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
bins = np.linspace(-0.3, 1, 66)
ax = axes[0]
ax.hist(DATA['baseline']['imp'], bins=bins, density=True, color='#d0d0d0', label='impostor (baseline)')
for cname in conds:
    ax.hist(DATA[cname]['gen_by_id'].ravel(), bins=bins, density=True, histtype='step', lw=2, color=COLOR[cname], label=f'genuine {cname}')
ax.axvline(TAU, color='#444', lw=1, ls='--')
ax.text(TAU + 0.01, 0.96, f'τ = {TAU:.2f}', fontsize=8, transform=ax.get_xaxis_transform(), va='top')
ax.set(xlabel='ArcFace cosine similarity', ylabel='density', title='Genuine vs impostor scores')
ax.legend(fontsize=7, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)

ax = axes[1]
for cname in conds:
    s = SUMMARY.loc[cname]
    ax.errorbar(s.intra_lpips, s.ret_cos, xerr=[[s.intra_lpips - s.intra_lpips_lo], [s.intra_lpips_hi - s.intra_lpips]],
                yerr=[[s.ret_cos - s.ret_cos_lo], [s.ret_cos_hi - s.ret_cos]], fmt='o', ms=8, color=COLOR[cname],
                mec='white', mew=2, elinewidth=1.5, capsize=0)
    ax.annotate(cname, (s.intra_lpips, s.ret_cos), textcoords='offset points', xytext=(7, 4), fontsize=8, color='#333')
ax.axhline(TAU, color='#444', lw=1, ls='--')
ax.set(xlabel='intra-class LPIPS (visual variation →)', ylabel='cosine to baseline centroid',
       title='Identity retention vs variation (95% CI over identities)')
fig.tight_layout(); fig.savefig(f'{OUT}/figs/scores_tradeoff.png', dpi=150); plt.show()
""")

md(r"""
## 7. Reading the results

- `ctx_cos` is the achieved $\cos(v', v)$ in the conditioning space; `eff_cmin` is the $c_{min}$ actually used (Eq. 6 raises it for `cmin0.4_safe`).
- `gen_cos` / `EER` / `FDR`: lower genuine similarity means more intra-class variation; EER and FDR show whether identities stay separable. IDperturb should lower `gen_cos` and raise `intra_lpips` relative to `baseline` while keeping EER low and `ret_share` high.
- `noise` (the official Gaussian option, unscaled) moves $v'$ almost orthogonal to $v$ ($\cos \approx 0.04$), so it is expected to destroy identity: it is a sanity bound, not a matched-strength baseline.
- Same-noise grids: each column shares $x_T$, so what changes along a column is caused by the perturbed embedding alone.
""")

code(r"""
import shutil
# summaries and figures only: the sample npz files stay in OUT
tmp = f'/content/idperturb_{RUN_MODE}_export'; shutil.rmtree(tmp, ignore_errors=True)
shutil.copytree(OUT, tmp, ignore=shutil.ignore_patterns('samples'))
zip_path = shutil.make_archive(tmp, 'zip', tmp)
print(zip_path, os.path.getsize(zip_path) // 1024, 'KB')
try:
    from google.colab import files; files.download(zip_path)
except Exception as e:
    print('download manually:', e)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "HCSD_P12_IDperturb_original.ipynb")
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(out)
