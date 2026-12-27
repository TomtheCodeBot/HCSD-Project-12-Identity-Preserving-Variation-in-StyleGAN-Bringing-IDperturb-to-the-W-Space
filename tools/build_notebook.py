import json, sys
from pathlib import Path

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# HCSD Project 12: Identity-Preserving Variation in StyleGAN (IDperturb in W space)

**Research question.** Can angular perturbation inspired by IDperturb (Boutros et al., CVPR 2026) increase intra-class variation in StyleGAN-generated faces while retaining identity, and how does it compare with matched Gaussian perturbation?

**What IDperturb does** (official `sample.py`, `smooth_batch_vectors`): given a unit identity embedding $v$, draw $c \sim U(c_{min}, 1)$, a random direction $n \perp v$, and condition on $v' = c\,v + \sqrt{1-c^2}\,n$. With `safe_min_cos`, $c_{min}$ is raised to $\max_j \sqrt{(1+\cos(v,v_j))/2}$ (Eq. 6, half-angle to the nearest other identity).

**Transfer to StyleGAN2-ADA (FFHQ 1024)** — exploratory, *not* equivalent (W is not an identity space and not unit-normalized):

| Method | Perturbation |
|---|---|
| `baseline` | none: the anchor latent is left unchanged and only StyleGAN's per-layer noise is resampled (the variation an unmodified StyleGAN gives for one latent); stored with $c_{min}=1$ |
| `Z_ang` | IDperturb rule applied to $z$ (Z is effectively a hypersphere: mapping normalizes $z$), then map + truncate |
| `W_ang` | IDperturb rule applied to the centered offset $d = w - \bar w$; **norm rule: $\lVert d'\rVert = \lVert d\rVert$** (rotation only) |
| `W_gauss` | baseline: $w + \lVert\Delta\rVert\,\hat\epsilon$, $\hat\epsilon$ isotropic; $\lVert\Delta\rVert$ matched **per sample** to the paired `W_ang` displacement |
| `Wp_coarse/middle/fine` | the same `W_ang` samples written only into W+ layers 0–3 / 4–7 / 8–17 |
| `W_ang_safe` | `W_ang` at $c_{min}=0.4$ with the Eq. 6 bound computed among anchor offsets |

The strength knob is $c_{min}$ (lower = stronger). `W_ang`, `W_gauss` and `Wp_*` use the *same* random draws per anchor, so comparisons are paired.

**Evaluation.** InsightFace `buffalo_l` (SCRFD detection + 5-point alignment + ArcFace R50, `w600k_r50`) for every face-recognition measurement; threshold $\tau$ calibrated at FMR = 1e-3 on impostor pairs from a disjoint synthetic identity set. Identity retention = cos(variant, anchor) and share ≥ τ (detection failures counted as not retained, and reported). Intra-class variation = 1 − mean pairwise cos among variants, and mean pairwise LPIPS. Inter-class separation = rank-1 correctness against all anchors and the margin to the nearest other anchor. FIQA is omitted (optional in the handout).

Fixed: generator, anchor latents, truncation ψ, per-layer noise (`noise_mode='const'`), all seeds. Set `RUN_MODE='quick'` for a ~5 min smoke test first.

**Outputs** in `OUT` (Google Drive by default): per-image and per-anchor tables, embeddings, figures, and with `SAVE_IMAGES` every generated image as JPEG, one zip per condition in `OUT/images` (`<method>_<c_min>.zip` with `a<anchor>_v<variant>.jpg`, plus `anchors.zip`).
""")

code(r"""
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
!pip -q install insightface lpips
# a CPU-only `onnxruntime` shadows onnxruntime-gpu (both own the `onnxruntime` module): keep only the GPU build
!pip -q uninstall -y onnxruntime onnxruntime-gpu && pip -q install onnxruntime-gpu
![ -d /content/stylegan2-ada-pytorch ] || git clone -q https://github.com/NVlabs/stylegan2-ada-pytorch.git /content/stylegan2-ada-pytorch
![ -f /content/ffhq.pkl ] || wget -q -O /content/ffhq.pkl https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl
!ls -la /content/ffhq.pkl
""")

code(r"""
RUN_MODE = 'quick'           # 'quick' = smoke test, 'full' = protocol scale

FULL = RUN_MODE == 'full'
N_ANCHORS   = 100 if FULL else 16
K           = 10                                   # variants per anchor per condition
C_MIN_LIST  = [0.95, 0.85, 0.7, 0.55, 0.4] if FULL else [0.85, 0.55]
SAFE_C_MIN  = 0.4
METHODS     = ['Z_ang', 'W_ang', 'W_gauss', 'Wp_coarse', 'Wp_middle', 'Wp_fine']
PSI         = 0.7                                  # truncation for anchors and calibration identities
N_CAL       = 500 if FULL else 150                 # disjoint identities for impostor-threshold calibration
FMR         = 1e-3
ANCHOR_SEED0, CAL_SEED0 = 0, 100000
LAYER_GROUPS = {'coarse': range(0, 4), 'middle': range(4, 8), 'fine': range(8, 18)}   # 18 ws at 1024^2
GEN_BATCH, ANCHOR_CHUNK = 8, 8
IMG_RES     = 512                                  # generated 1024^2 images are area-downsampled to this
DET_SIZE    = (320, 320)
GRID_ANCHORS = [0, 1, 2]
USE_DRIVE   = True                                 # write results to Google Drive: Colab deletes /content on idle
SAVE_IMAGES = True                                 # keep every generated image (the measured 512 px array as JPEG)
JPEG_Q      = 92                                   # ~2 to 3 GB for the full run; measurements use the uncompressed arrays

OUT = f'/content/p12_{RUN_MODE}'
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = f'/content/drive/MyDrive/hcsd_p12_{RUN_MODE}'
import os; os.makedirs(OUT, exist_ok=True); os.makedirs(f'{OUT}/figs', exist_ok=True)
print(OUT)
""")

code(r"""
import sys, time, json, hashlib, itertools, warnings, io, zipfile, shutil
from PIL import Image
import numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, '/content/stylegan2-ada-pytorch')
import dnnlib, legacy
from torch_utils.ops import bias_act, upfirdn2d
# the custom CUDA kernels do not build against Colab's CUDA 13 toolchain, and upfirdn2d retries the build on
# every call; the reference PyTorch implementations give the same outputs
bias_act._init = lambda: False
upfirdn2d._init = lambda: False

device = torch.device('cuda')
t0 = time.time()
with open('/content/ffhq.pkl', 'rb') as f:
    G = legacy.load_network_pkl(f)['G_ema'].to(device).eval().requires_grad_(False)
NUM_WS, Z_DIM, W_DIM = G.num_ws, G.z_dim, G.w_dim
W_AVG = G.mapping.w_avg.detach().float().cpu()
assert NUM_WS == 18 and W_DIM == 512

import onnxruntime as ort
ort.preload_dlls()
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name='buffalo_l', allowed_modules=['detection', 'recognition'],
                  providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
fa.prepare(ctx_id=0, det_size=DET_SIZE)
ort_providers = fa.models['recognition'].session.get_providers()

import lpips
lp_net = lpips.LPIPS(net='alex', verbose=False).to(device).eval()

import insightface
env = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
           onnxruntime=ort.__version__, ort_providers=ort_providers, insightface=insightface.__version__,
           lpips_net='alex', generator='stylegan2-ada-pytorch ffhq.pkl (G_ema, 1024)', fr_model='insightface buffalo_l',
           psi=PSI, noise_mode='const', det_size=DET_SIZE, img_res=IMG_RES)
json.dump(env, open(f'{OUT}/env.json', 'w'), indent=1)
print(json.dumps(env, indent=1)); print(f'models loaded in {time.time()-t0:.0f}s')
if 'CUDAExecutionProvider' not in ort_providers:
    warnings.warn('InsightFace is running on CPU: the full run will be much slower.')
""")

md(r"""
## Generation, embedding and perturbation utilities
""")

code(r"""
def z_from_seed(seed):
    return torch.from_numpy(np.random.RandomState(seed).randn(Z_DIM)).float()

@torch.no_grad()
def map_z(z):
    return G.mapping(z.to(device), None, truncation_psi=PSI)[:, 0].float().cpu()

@torch.no_grad()
def synth(ws, noise_mode='const'):
    out = []
    for i in range(0, len(ws), GEN_BATCH):
        img = G.synthesis(ws[i:i+GEN_BATCH].to(device), noise_mode=noise_mode).float()
        img = F.interpolate(img, size=(IMG_RES, IMG_RES), mode='area')
        out.append(((img.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu())
    return torch.cat(out).numpy()

def render(m, ws, a):
    # all K variants of one anchor; the baseline is the only condition with resampled per-layer noise, seeded per anchor
    if m != 'baseline': return synth(ws)
    torch.manual_seed(1_000_000 + a); return synth(ws, 'random')

def broadcast(w):
    return w[:, None].repeat(1, NUM_WS, 1)

def jpeg(im):
    buf = io.BytesIO(); Image.fromarray(im).save(buf, 'JPEG', quality=JPEG_Q); return buf.getvalue()

def save_images(name, files):
    # files: [(file name, JPEG bytes)]. One zip per condition, written locally and moved when complete: Drive gets
    # one file instead of a thousand, and an interrupted condition leaves nothing behind.
    tmp = f'/content/_{name}.zip'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:
        for n, b in files: z.writestr(n, b)
    os.makedirs(f'{OUT}/images', exist_ok=True); shutil.move(tmp, f'{OUT}/images/{name}.zip')

def embed(imgs):
    E = np.full((len(imgs), 512), np.nan, np.float32)
    for i, im in enumerate(imgs):
        faces = fa.get(np.ascontiguousarray(im[:, :, ::-1]))
        if faces:
            f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            E[i] = f.normed_embedding
    return E

@torch.no_grad()
def to_lp(imgs):
    t = torch.from_numpy(imgs).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1
    return F.interpolate(t, size=(256, 256), mode='area')

@torch.no_grad()
def lpips_pairs(a, b, bs=64):
    return torch.cat([lp_net(a[i:i+bs], b[i:i+bs]).flatten() for i in range(0, len(a), bs)]).cpu().numpy()

def gen_for(*key):
    return torch.Generator().manual_seed(int(hashlib.sha256(repr(key).encode()).hexdigest()[:15], 16))

def angular_perturb(v, n, c_min, gen, c_max=1.0):
    # IDperturb smooth_batch_vectors, generalised to a non-unit vector: the norm of v is kept.
    v = v.double(); r = v.norm(); u = v / r
    c = c_min + torch.rand(n, generator=gen, dtype=torch.float64) * (c_max - c_min)
    s = (1 - c**2).clamp_min(0).sqrt()
    noise = torch.randn(n, v.numel(), generator=gen, dtype=torch.float64)
    noise = F.normalize(noise - (noise @ u)[:, None] * u, dim=1)
    return (r * (c[:, None] * u + s[:, None] * noise)).float()

def eq6_lower_bound(V, base_lb):
    U = F.normalize(V.double(), dim=1); S = U @ U.T
    S.fill_diagonal_(-1.0)
    return torch.clamp(torch.sqrt((1 + S.clamp(-1 + 1e-8, 1 - 1e-8).max(1).values) / 2), min=base_lb).float()

# sanity checks of the perturbation geometry
_v = torch.randn(512) * 7
_p = angular_perturb(_v, 2000, 0.6, gen_for('test'))
_c = F.cosine_similarity(_p, _v[None]).numpy()
assert np.allclose(_p.norm(dim=1).numpy(), _v.norm().item(), rtol=1e-4) and _c.min() >= 0.6 - 1e-4 and _c.max() <= 1 + 1e-4
print('angular_perturb ok: cos range', _c.min().round(3), _c.max().round(3), 'mean', _c.mean().round(3))
""")

md(r"""
## Anchor identities and threshold calibration

Anchors are the first `N_ANCHORS` seeds whose image yields a detected face (rejected seeds are logged). The calibration set uses disjoint seeds; τ is the (1 − FMR) quantile of all impostor cosines among calibration identities.
""")

code(r"""
def collect_identities(seed0, n, chunk=16):
    seeds, Z, W, E, imgs, rejected = [], [], [], [], [], []
    s = seed0
    while len(seeds) < n:
        zs = torch.stack([z_from_seed(x) for x in range(s, s + chunk)])
        ws = map_z(zs); im = synth(broadcast(ws)); e = embed(im)
        for j in range(chunk):
            if len(seeds) == n: break
            if np.isnan(e[j, 0]): rejected.append(s + j); continue
            seeds.append(s + j); Z.append(zs[j]); W.append(ws[j]); E.append(e[j]); imgs.append(im[j])
        s += chunk
    return seeds, torch.stack(Z), torch.stack(W), np.stack(E), np.stack(imgs), rejected

t0 = time.time()
A_SEEDS, Z_A, W_A, E_A, A_IMGS, A_REJ = collect_identities(ANCHOR_SEED0, N_ANCHORS)
D_A = W_A - W_AVG
A_LP = to_lp(A_IMGS)
SAFE_C = eq6_lower_bound(D_A, SAFE_C_MIN)
if SAVE_IMAGES:
    save_images('anchors', [(f'a{i:03d}_seed{s}.jpg', jpeg(im)) for i, (s, im) in enumerate(zip(A_SEEDS, A_IMGS))])
C_SEEDS, _, _, E_C, _, C_REJ = collect_identities(CAL_SEED0, N_CAL)

iu = np.triu_indices(len(E_C), 1)
IMP = (E_C @ E_C.T)[iu]
TAU = float(np.quantile(IMP, 1 - FMR)); TAU_1E2 = float(np.quantile(IMP, 1 - 1e-2))
AA = (E_A @ E_A.T)[np.triu_indices(N_ANCHORS, 1)]

calib = dict(tau_fmr1e3=TAU, tau_fmr1e2=TAU_1E2, n_impostor_pairs=int(len(IMP)), anchor_seeds_rejected=A_REJ,
             cal_seeds_rejected=C_REJ, anchor_pairs_above_tau=int((AA >= TAU).sum()),
             anchor_offset_norm_mean=float(D_A.norm(dim=1).mean()), eq6_lb_mean=float(SAFE_C.mean()),
             eq6_lb_min=float(SAFE_C.min()), eq6_lb_max=float(SAFE_C.max()))
json.dump(calib, open(f'{OUT}/calibration.json', 'w'), indent=1)
print(json.dumps(calib, indent=1)); print(f'{time.time()-t0:.0f}s')
""")

code(r"""
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].hist(IMP, bins=100, density=True, alpha=.7, label=f'calibration impostors (n={len(IMP)})')
ax[0].hist(AA, bins=50, density=True, alpha=.5, label='anchor-anchor pairs')
ax[0].axvline(TAU, c='k', ls='--', label=f'τ @ FMR 1e-3 = {TAU:.3f}'); ax[0].set_xlabel('ArcFace cosine'); ax[0].legend(fontsize=8)
ax[1].hist(SAFE_C.numpy(), bins=30); ax[1].set_xlabel('Eq. 6 lower bound on c (W offsets)'); ax[1].set_title('per-anchor safe c_min')
plt.tight_layout(); plt.savefig(f'{OUT}/figs/calibration.png', dpi=130); plt.show()
""")

md(r"""
## Perturbation variants

`W_ang`, `W_gauss` and `Wp_*` draw from the same generator key per (c_min, anchor), so for a given anchor they share the angular samples and `W_gauss` matches each sample's displacement norm exactly.
""")

code(r"""
WAVG = W_AVG

def variants(method, c, a):
    wa = W_A[a]
    if method == 'baseline':
        return broadcast(wa[None].repeat(K, 1)), torch.zeros(K)
    if method == 'Z_ang':
        w = map_z(angular_perturb(Z_A[a], K, c, gen_for('Z', c, a)))
        return broadcast(w), (w - wa).norm(dim=1)
    if method == 'W_ang_safe':
        w_ang = WAVG + angular_perturb(D_A[a], K, float(SAFE_C[a]), gen_for('W_safe', a))
    else:
        w_ang = WAVG + angular_perturb(D_A[a], K, c, gen_for('W', c, a))
    delta = w_ang - wa
    if method == 'W_gauss':
        eps = F.normalize(torch.randn(K, W_DIM, generator=gen_for('gauss', c, a)), dim=1)
        w = wa + delta.norm(dim=1, keepdim=True) * eps
        return broadcast(w), (w - wa).norm(dim=1)
    if method.startswith('Wp_'):
        ws = wa[None, None].repeat(K, NUM_WS, 1).clone()
        ws[:, list(LAYER_GROUPS[method[3:]])] = w_ang[:, None]
        return ws, delta.norm(dim=1)
    return broadcast(w_ang), delta.norm(dim=1)

CONDITIONS = [('baseline', 1.0)] + [(m, c) for c in C_MIN_LIST for m in METHODS] + [('W_ang_safe', SAFE_C_MIN)]
PAIR_I, PAIR_J = map(np.array, zip(*itertools.combinations(range(K), 2)))
print(len(CONDITIONS), 'conditions x', N_ANCHORS, 'anchors x', K, 'variants =', len(CONDITIONS) * N_ANCHORS * K, 'images')
""")

md(r"""
## Main experiment (resumable: each finished condition is saved and skipped on re-run)
""")

code(r"""
def run_condition(m, c):
    rows, grp, embs, jpgs = [], [], [], []
    for a0 in range(0, N_ANCHORS, ANCHOR_CHUNK):
        idx = list(range(a0, min(a0 + ANCHOR_CHUNK, N_ANCHORS)))
        out = [variants(m, c, a) for a in idx]
        if m == 'baseline':   # per anchor, so the grid cell regenerates exactly the scored images
            imgs = np.concatenate([render(m, o[0], a) for o, a in zip(out, idx)])
        else:
            imgs = synth(torch.cat([o[0] for o in out]))
        E = embed(imgs); T = to_lp(imgs); embs.append(E)
        if SAVE_IMAGES:
            jpgs += [(f'a{a:03d}_v{k}.jpg', jpeg(imgs[j*K + k])) for j, a in enumerate(idx) for k in range(K)]
        for j, a in enumerate(idx):
            Ej, Tj, disp = E[j*K:(j+1)*K], T[j*K:(j+1)*K], out[j][1].numpy()
            valid = ~np.isnan(Ej[:, 0])
            S = np.where(valid[:, None], np.nan_to_num(Ej) @ E_A.T, np.nan)
            own = S[:, a]
            S_oth = S.copy(); S_oth[:, a] = -np.inf
            max_oth = S_oth.max(1)
            rank1 = np.where(valid, np.nan_to_num(S, nan=-9).argmax(1) == a, False)
            lp_anchor = lpips_pairs(Tj, A_LP[a:a+1].expand(K, -1, -1, -1))
            lp_pair = lpips_pairs(Tj[PAIR_I], Tj[PAIR_J])
            Ev = Ej[valid]
            intra_cos = float((Ev @ Ev.T)[np.triu_indices(len(Ev), 1)].mean()) if len(Ev) >= 2 else np.nan
            for k in range(K):
                rows.append(dict(method=m, c_min=c, anchor=a, k=k, detected=bool(valid[k]), cos_anchor=own[k],
                                 max_cos_other=max_oth[k], rank1=bool(rank1[k]), lpips_anchor=lp_anchor[k], latent_disp=disp[k]))
            grp.append(dict(method=m, c_min=c, anchor=a, n_valid=int(valid.sum()), intra_cos=intra_cos,
                            intra_lpips=float(lp_pair.mean())))
    # rows are anchor-major (anchor a, variant k at a*K + k); NaN rows = no face detected
    return pd.DataFrame(rows), pd.DataFrame(grp), np.concatenate(embs).astype(np.float16), jpgs

t_start = time.time(); done_now = 0
for i, (m, c) in enumerate(CONDITIONS):
    fv, fg, fe = f'{OUT}/var_{m}_{c}.parquet', f'{OUT}/grp_{m}_{c}.parquet', f'{OUT}/emb_{m}_{c}.npy'
    fz = [f'{OUT}/images/{m}_{c}.zip'] if SAVE_IMAGES else []
    if all(os.path.exists(f) for f in [fv, fg, fe] + fz): continue
    t0 = time.time()
    dv, dg, de, jpgs = run_condition(m, c)
    if SAVE_IMAGES: save_images(f'{m}_{c}', jpgs)
    dv.to_parquet(fv); dg.to_parquet(fg); np.save(fe, de); done_now += 1
    el = time.time() - t_start; left = sum(not os.path.exists(f'{OUT}/var_{mm}_{cc}.parquet') for mm, cc in CONDITIONS)
    print(f'[{i+1}/{len(CONDITIONS)}] {m:11s} c_min={c:<5} {time.time()-t0:5.0f}s | det {dv.detected.mean():.3f} '
          f'cos {dv.cos_anchor.mean():.3f} share>=tau {(dv.cos_anchor >= TAU).mean():.3f} intra_cos {dg.intra_cos.mean():.3f} '
          f'| ETA {el/done_now*left/60:.0f} min', flush=True)
print(f'all conditions done ({(time.time()-t_start)/60:.1f} min this session)')
""")

md(r"""
## Aggregate results (95% bootstrap CIs over anchors)
""")

code(r"""
V = pd.concat([pd.read_parquet(f'{OUT}/var_{m}_{c}.parquet') for m, c in CONDITIONS], ignore_index=True)
GR = pd.concat([pd.read_parquet(f'{OUT}/grp_{m}_{c}.parquet') for m, c in CONDITIONS], ignore_index=True)
V['retained'] = V.detected & (V.cos_anchor >= TAU)
V['margin'] = V.cos_anchor - V.max_cos_other

per_anchor = (V.groupby(['method', 'c_min', 'anchor'])
                .agg(retained=('retained', 'mean'), cos_anchor=('cos_anchor', 'mean'), rank1=('rank1', 'mean'))
                .reset_index().merge(GR, on=['method', 'c_min', 'anchor']))
per_anchor['id_var'] = 1 - per_anchor.intra_cos

rng = np.random.default_rng(0)
BOOT = rng.integers(0, N_ANCHORS, size=(1000, N_ANCHORS))
def ci(x):
    x = np.asarray(x, float); b = np.nanmean(x[BOOT], axis=1)
    return np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)

from sklearn.metrics import roc_curve
ANCHOR_OF = np.repeat(np.arange(N_ANCHORS), K)
def verification(m, c):
    # genuine = two detected variants of the same anchor, impostor = detected variants of different anchors;
    # undetected variants are left out of both sets (their rate is det_fail)
    E = np.load(f'{OUT}/emb_{m}_{c}.npy').astype(np.float32)
    ok = ~np.isnan(E[:, 0]); E, ids = E[ok], ANCHOR_OF[ok]
    iu = np.triu_indices(len(E), 1); s = (E @ E.T)[iu]; same = ids[iu[0]] == ids[iu[1]]
    gen, imp = s[same], s[~same]
    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(gen)), np.zeros(len(imp))], np.r_[gen, imp])
    j = np.argmin(np.abs(fpr - (1 - tpr)))
    return dict(gen_cos=gen.mean(), imp_cos=imp.mean(), EER=(fpr[j] + 1 - tpr[j]) / 2, FNMR_at_tau=(gen < TAU).mean(),
                FMR_at_tau=(imp >= TAU).mean(), FDR=(gen.mean() - imp.mean()) ** 2 / (gen.var() + imp.var()),
                n_gen=len(gen), n_imp=len(imp))

recs = []
for (m, c), d in V.groupby(['method', 'c_min'], sort=False):
    pa = per_anchor[(per_anchor.method == m) & (per_anchor.c_min == c)].sort_values('anchor')
    dd = d[d.detected]
    r = dict(method=m, c_min=c, n_img=len(d), det_fail=1 - d.detected.mean(),
             retention_share=d.retained.mean(), cos_anchor=dd.cos_anchor.mean(),
             id_var=pa.id_var.mean(), intra_lpips=pa.intra_lpips.mean(), lpips_anchor=d.lpips_anchor.mean(),
             rank1=dd.rank1.mean(), margin=dd.margin.mean(), latent_disp=d.latent_disp.mean())
    r['retention_lo'], r['retention_hi'] = ci(pa.retained); r['id_var_lo'], r['id_var_hi'] = ci(pa.id_var)
    r.update(verification(m, c))
    recs.append(r)
SUMMARY = pd.DataFrame(recs)
SUMMARY.to_csv(f'{OUT}/summary.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
print(f'tau (FMR 1e-3) = {TAU:.3f}')
SUMMARY.round(3)
""")

code(r"""
COL = {'Z_ang': 'tab:purple', 'W_ang': 'tab:blue', 'W_gauss': 'tab:gray', 'Wp_coarse': 'tab:red',
       'Wp_middle': 'tab:orange', 'Wp_fine': 'tab:green', 'W_ang_safe': 'black'}
main = SUMMARY[SUMMARY.method.isin(METHODS)]; safe = SUMMARY[SUMMARY.method == 'W_ang_safe']
base = SUMMARY[SUMMARY.method == 'baseline']

fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
for m, d in main.groupby('method', sort=False):
    d = d.sort_values('c_min', ascending=False)
    ax[0].errorbar(d.c_min, d.retention_share, yerr=[d.retention_share - d.retention_lo, d.retention_hi - d.retention_share],
                   marker='o', c=COL[m], label=m, capsize=3)
    for a_, x in ((ax[1], 'id_var'), (ax[2], 'intra_lpips')):
        # per-point c_min text labels piled up near retention 1.0, so strength is encoded as marker size
        a_.plot(d[x], d.retention_share, c=COL[m], label=m)
        a_.scatter(d[x], d.retention_share, s=15 + 150 * (1 - d.c_min), color=COL[m], zorder=3)
for a_, x in ((ax[1], 'id_var'), (ax[2], 'intra_lpips')):
    a_.scatter(safe[x], safe.retention_share, marker='*', s=160, c='k', label='W_ang_safe', zorder=5)
    a_.scatter(base[x], base.retention_share, marker='X', s=90, c='k', label='baseline (noise only)', zorder=5)
    a_.text(0.98, 0.04, 'marker size grows with strength (lower c_min)', transform=a_.transAxes, ha='right', fontsize=7, alpha=.7)
ax[1].legend(fontsize=8, loc='lower left')
ax[0].scatter(base.c_min, base.retention_share, marker='X', s=90, c='k', label='baseline (noise only)', zorder=5)
ax[0].invert_xaxis(); ax[0].set_xlabel('c_min (lower = stronger)'); ax[0].set_ylabel(f'share retained (cos ≥ τ={TAU:.2f})')
ax[1].set_xlabel('identity variation: 1 − mean pairwise ArcFace cos'); ax[2].set_xlabel('mean pairwise LPIPS among variants')
for a_ in ax: a_.grid(alpha=.3); a_.set_ylim(-0.02, 1.02)
ax[0].legend(fontsize=8); ax[0].set_title('retention vs strength'); ax[1].set_title('retention vs identity variation'); ax[2].set_title('retention vs perceptual variation')
plt.tight_layout(); plt.savefig(f'{OUT}/figs/retention_tradeoff.png', dpi=130); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for m, d in main.groupby('method', sort=False):
    d = d.sort_values('c_min', ascending=False)
    ax[0].plot(d.c_min, d.rank1, marker='o', c=COL[m], label=m)
    ax[1].plot(d.c_min, d.margin, marker='o', c=COL[m], label=m)
    ax[2].plot(d.latent_disp, d.cos_anchor, marker='o', c=COL[m], label=m)
for a_ in ax[:2]: a_.invert_xaxis(); a_.set_xlabel('c_min (lower = stronger)'); a_.grid(alpha=.3)
ax[0].set_ylabel('rank-1: own anchor is nearest'); ax[1].set_ylabel('cos(own) − max cos(other anchors)')
ax[2].set_xlabel('mean ‖Δw‖ (latent displacement)'); ax[2].set_ylabel('mean cos to anchor'); ax[2].grid(alpha=.3)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(f'{OUT}/figs/interclass.png', dpi=130); plt.show()

mid = C_MIN_LIST[len(C_MIN_LIST) // 2]
dmid = V[(V.c_min == mid) & V.detected & V.method.isin(METHODS)]
fig, ax = plt.subplots(figsize=(10, 3.6))
order = [m for m in METHODS if m in dmid.method.unique()]
ax.violinplot([dmid[dmid.method == m].cos_anchor for m in order], showmedians=True)
ax.set_xticks(range(1, len(order) + 1), order); ax.axhline(TAU, c='k', ls='--', lw=1)
ax.set_ylabel('cos to anchor'); ax.set_title(f'identity retention distribution at c_min = {mid}')
plt.tight_layout(); plt.savefig(f'{OUT}/figs/retention_violin.png', dpi=130); plt.show()
""")

md(r"""
## Image grids (regenerated deterministically from the same seeds)
""")

code(r"""
def tile_grid(rows, labels, col_labels, path, title, tile=160):
    nr, nc = len(rows), len(rows[0])
    fig, ax = plt.subplots(nr, nc, figsize=(nc * 1.45, nr * 1.6))
    ax = np.atleast_2d(ax)
    for r in range(nr):
        for cc in range(nc):
            im, cap = rows[r][cc]
            ax[r, cc].imshow(im); ax[r, cc].set_xticks([]); ax[r, cc].set_yticks([])
            ax[r, cc].set_xlabel(cap, fontsize=6, labelpad=1)
            if cc == 0: ax[r, cc].set_ylabel(labels[r], fontsize=7)
            if r == 0: ax[r, cc].set_title(col_labels[cc], fontsize=7)
    fig.suptitle(title, fontsize=9); plt.tight_layout(); plt.savefig(path, dpi=110); plt.show()

N_SHOW = 6
for a in GRID_ANCHORS:
    rows, labels = [], []
    for m in ['baseline'] + METHODS + ['W_ang_safe']:
        ws, _ = variants(m, mid if m != 'W_ang_safe' else SAFE_C_MIN, a)
        im = render(m, ws, a)[:N_SHOW]; e = embed(im)
        cos = [('miss' if np.isnan(x[0]) else f'{float(x @ E_A[a]):.2f}') for x in e]
        rows.append([(A_IMGS[a], 'anchor')] + [(im[k], cos[k]) for k in range(N_SHOW)]); labels.append(m)
    tile_grid(rows, labels, ['anchor'] + [f'v{k}' for k in range(N_SHOW)], f'{OUT}/figs/grid_anchor{a}_c{mid}.png',
              f'anchor {a} (seed {A_SEEDS[a]}), c_min={mid} (baseline: no perturbation; W_ang_safe: {float(SAFE_C[a]):.2f}); caption = cos to anchor')

a = GRID_ANCHORS[0]
for m in ['W_ang', 'W_gauss', 'Z_ang']:
    rows = []
    for c in C_MIN_LIST:
        ws, _ = variants(m, c, a); im = synth(ws[:N_SHOW]); e = embed(im)
        cos = [('miss' if np.isnan(x[0]) else f'{float(x @ E_A[a]):.2f}') for x in e]
        rows.append([(A_IMGS[a], 'anchor')] + [(im[k], cos[k]) for k in range(N_SHOW)])
    tile_grid(rows, [f'c_min={c}' for c in C_MIN_LIST], ['anchor'] + [f'v{k}' for k in range(N_SHOW)],
              f'{OUT}/figs/sweep_{m}_anchor{a}.png', f'{m}: strength sweep, anchor {a}')
""")

md(r"""
## Data-driven summary

Selects, among conditions keeping ≥ 95% of variants above τ and ≥ 99% rank-1, the one with the highest identity variation. Treat it as a pointer for the report, not a conclusion: check the CIs, the grids, and whether `W_ang` beats `W_gauss` at matched displacement (a negative result is a valid outcome).
""")

code(r"""
ok = SUMMARY[(SUMMARY.retention_share >= 0.95) & (SUMMARY.rank1 >= 0.99)]
print('admissible conditions:', len(ok), 'of', len(SUMMARY))
if len(ok):
    best = ok.sort_values('id_var', ascending=False).iloc[0]
    print(f"highest identity variation under the constraint: {best.method} @ c_min={best.c_min}: "
          f"id_var={best.id_var:.3f} [{best.id_var_lo:.3f},{best.id_var_hi:.3f}], retention={best.retention_share:.3f}, "
          f"intra LPIPS={best.intra_lpips:.3f}")

wa = SUMMARY[SUMMARY.method == 'W_ang'].set_index('c_min'); wg = SUMMARY[SUMMARY.method == 'W_gauss'].set_index('c_min')
cmp = pd.DataFrame({'ret_W_ang': wa.retention_share, 'ret_W_gauss': wg.retention_share,
                    'idvar_W_ang': wa.id_var, 'idvar_W_gauss': wg.id_var, 'disp': wa.latent_disp})
pa = per_anchor.pivot_table(index=['c_min', 'anchor'], columns='method', values='retained')
cmp['paired_ret_diff(ang-gauss)'] = (pa['W_ang'] - pa['W_gauss']).groupby(level='c_min').mean()
cmp.to_csv(f'{OUT}/w_ang_vs_w_gauss.csv')
print('\nW_ang vs matched W_gauss (same anchors, same displacement norms):'); print(cmp.round(3))
""")

code(r"""
# tables and figures only: the image zips stay in OUT/images
tmp = f'/content/hcsd_p12_{RUN_MODE}_results'; shutil.rmtree(tmp, ignore_errors=True)
shutil.copytree(OUT, tmp, ignore=shutil.ignore_patterns('images'))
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
out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "notebooks" / "HCSD_P12_IDperturb_StyleGAN.ipynb")
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(out)
