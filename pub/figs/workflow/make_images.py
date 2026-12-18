"""illustration PNGs for the Fig 1 workflow-slide draft, from a real Sim on
A1's landscape (A1 settings) plus one real census GDM (Claude, 2026-12-17)"""
import pickle
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse
from scipy.stats import norm, chi2
import common as C
from lovebirds import Sim

# NOTE: images go to img/ beside this script (run with anal/ and src/ on
#       PYTHONPATH, for common.py and lovebirds)
OUT = Path(__file__).resolve().parent / 'img'
OUT.mkdir(parents=True, exist_ok=True)
# planned layer colours (Okabe-Ito orange, bluish green, reddish purple)
LCOL = ['#E69F00', '#009E73', '#CC79A7']
ACC = '#fc0356'          # my accent: every appearance of s
DARK = '#3a3a3a'
CMAPS = [LinearSegmentedColormap.from_list(f'l{k}', ['#ffffff', c])
         for k, c in enumerate(LCOL)]
mpl.rcParams.update({'font.size': 9, 'axes.edgecolor': DARK,
                     'axes.labelcolor': DARK, 'xtick.color': DARK,
                     'ytick.color': DARK, 'font.family': 'DejaVu Sans'})


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=300, transparent=True,
                bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def trim(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


# A1 landscape, splines, and one Sim with A1's species settings
fenvs = C.make_fenvs()
env = C.make_env(fenvs)
sim = Sim(env=env, fenvs=fenvs, gamma=2500, niche_s_median=C.NICHE_S_MEDIAN,
          niche_s_logsd=C.NICHE_S_LOGSD, niche_s_min=C.NICHE_S_MIN,
          min_niche_overlap=C.MIN_NICHE_OVERLAP,
          max_poisson_lambda_across_spp=C.MAX_LAMBDA, seed=C.SEED, timeit=False)

# 1. raw layers e_k
fig, axs = plt.subplots(1, 3, figsize=(3.0, 1.0))
for k, ax in enumerate(axs):
    ax.imshow(env[k], cmap=CMAPS[k], vmin=0, vmax=1, interpolation='nearest')
    bare(ax)
save(fig, 'e_maps')

# 2. turnover functions f_k
fig, axs = plt.subplots(1, 3, figsize=(3.0, 1.05), sharey=True)
ymax = max(f.y.max() for f in fenvs)
for k, (f, ax) in enumerate(zip(fenvs, axs)):
    ax.plot(f.x, f.y, color=LCOL[k], lw=2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_ylim(0, ymax * 1.05)
    trim(ax)
save(fig, 'f_curves')
print('max spline height:', round(ymax, 3))

# 3. the landscape in spline units, u_k = f_k(e_k)
u = np.stack([f.transform(np.nan_to_num(e)).reshape(e.shape)
              for f, e in zip(fenvs, env)])
fig, axs = plt.subplots(1, 3, figsize=(3.0, 1.0))
for k, ax in enumerate(axs):
    ax.imshow(u[k], cmap=CMAPS[k], vmin=0, vmax=ymax, interpolation='nearest')
    bare(ax)
save(fig, 'u_maps')

# 4. one niche along one layer: in spline units (top) and raw units (bottom)
f = fenvs[1]
s, z = 0.1, 0.9
e_a = 0.3
u_a = float(f.transform(e_a))
c = u_a + s * z
uu = np.linspace(max(0, c - 4 * s), c + 4 * s, 400)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(2.9, 2.5))
a1.plot(uu, 2 * norm.sf(np.abs(uu - c) / s), color=DARK, lw=1.5)
a1.axvline(u_a, color='0.55', ls='--', lw=0.9)
a1.annotate('', xy=(c, 1.08), xytext=(u_a, 1.08),
            arrowprops=dict(arrowstyle='->', color=ACC, lw=1.2))
a1.text((u_a + c) / 2, 1.13, 's·z', color=ACC, ha='center', fontsize=8)
p1 = 2 * norm.sf(1)
a1.plot([c, c + s], [p1, p1], color=ACC, lw=2)
a1.text(c + s / 2, p1 + 0.05, 's', color=ACC, ha='center', fontsize=9,
        fontweight='bold')
a1.text(u_a - 0.01, 0.62, 'anchor', color='0.4', ha='right', fontsize=7)
a1.text(c + 0.012, 0.93, 'centre c', color=DARK, ha='left', fontsize=7)
a1.set_ylim(0, 1.25); a1.set_yticks([0, 1])
a1.set_xlabel('spline units, u = f(e)', fontsize=8)
a1.set_ylabel('P', fontsize=8)
a1.set_xticks([])
trim(a1)
ee = np.linspace(0, 1, 600)
a2.plot(ee, 2 * norm.sf(np.abs(f.transform(ee) - c) / s), color=LCOL[1], lw=1.5)
a2.axvline(e_a, color='0.55', ls='--', lw=0.9)
a2.set_yticks([0, 1]); a2.set_ylabel('P', fontsize=8)
a2.set_xlabel('raw units, e (same niche)', fontsize=8)
a2.set_xticks([0, 0.5, 1])
trim(a2)
fig.tight_layout(h_pad=0.6)
save(fig, 'niche_1d')

# 5. one niche in 2 layers: centre, widths, the p contour, the anchor inside it
s1, s2 = 0.12, 0.06
cc = np.array([0.5, 0.5])
zz = np.array([-1.1, 1.3])
anchor = cc - np.array([s1, s2]) * zz
fig, ax = plt.subplots(figsize=(2.2, 2.0))
for q, ls in ((0.5, '-'), (0.05, '--')):
    r = np.sqrt(chi2.isf(q, 2))
    ax.add_patch(Ellipse(cc, 2 * r * s1, 2 * r * s2, fill=False, color=DARK,
                         ls=ls, lw=1))
r05 = np.sqrt(chi2.isf(0.05, 2))
ax.text(cc[0] - r05 * s1 * 0.75, cc[1] + r05 * s2 * 0.9, 'P = p', fontsize=7,
        color=DARK, ha='right', va='bottom')
ax.plot(*cc, 'o', color=DARK, ms=4)
ax.plot(*anchor, 's', color='0.5', ms=4)
ax.annotate('', xy=cc, xytext=anchor,
            arrowprops=dict(arrowstyle='->', color=ACC, lw=1.1))
ax.plot([cc[0], cc[0] + s1], [cc[1], cc[1]], color=ACC, lw=2)
ax.plot([cc[0], cc[0]], [cc[1], cc[1] + s2], color=ACC, lw=2)
ax.text(cc[0] + s1 + 0.015, cc[1], 's₁', color=ACC, va='center', fontsize=8)
ax.text(cc[0], cc[1] + s2 + 0.03, 's₂', color=ACC, ha='center', fontsize=8)
ax.text(anchor[0] + 0.03, anchor[1] - 0.02, 'anchor', color='0.4', ha='left',
        va='top', fontsize=7)
ax.set_xlim(0.05, 0.95); ax.set_ylim(0.25, 0.75)
ax.set_aspect('equal')
ax.set_xlabel('u₁', fontsize=8); ax.set_ylabel('u₂', fontsize=8)
ax.set_xticks([]); ax.set_yticks([])
trim(ax)
save(fig, 'niche_2d')

# 6. one species' presence probability, and alpha
m = sim.mask.ravel()
site_env = np.stack([e.ravel()[m] for e in sim.env], axis=1)
P = sim._pres_probs(site_env)
rng_sizes = P.sum(axis=0)
sp = int(np.argsort(rng_sizes)[int(0.6 * len(rng_sizes))])
fig, ax = plt.subplots(figsize=(1.3, 1.3))
ax.imshow(P[:, sp].reshape(sim._dims), cmap='viridis', vmin=0, vmax=1,
          interpolation='nearest')
bare(ax)
save(fig, 'P_map')
alpha = np.array([len(cm) for cm in sim.comms], float).reshape(sim._dims)
fig, ax = plt.subplots(figsize=(1.3, 1.3))
ax.imshow(alpha, cmap='magma', interpolation='nearest')
bare(ax)
save(fig, 'alpha_map')

# 7. survey sites
pts = np.asarray(sim.draw_survey_sites(n=250, seed=C.SEED))
fig, ax = plt.subplots(figsize=(1.3, 1.3))
ax.imshow(np.ones(sim._dims), cmap='Greys', vmin=0, vmax=8,
          interpolation='nearest', extent=(0, sim._dims[1], 0, sim._dims[0]))
ax.plot(pts[:, 0], pts[:, 1], '.', color=DARK, ms=2)
bare(ax)
save(fig, 'survey_pts')

# 8. one real census GDM (presence/absence, 1000 random cells) vs the inputs
census = sim.sim_obs(scheme='perfect', abund=False, absen=True)
rows = np.sort(np.random.default_rng(C.SEED).choice(len(census), 1000,
                                                    replace=False))
tmp = OUT.parent / 'gdm_tmp'
tmp.mkdir(exist_ok=True)
fits, _ = sim.run_GDM(surveys=census.iloc[rows].reset_index(drop=True),
                      gdm_data_type='pres', implementation='py',
                      site_survey_filepath=str(tmp / 'sites.csv'),
                      env_rast_filepath=str(tmp / 'env.tif'),
                      fits_filepath=str(tmp / 'fits.csv'),
                      pca_rast_filepath=str(tmp / 'pca.tif'),
                      delete_intermed_files=True)
h_in = sum(f.y.max() - f.y.min() for f in fenvs)
h_fit = sum(np.ptp(fits[f'y.env_rast_{k + 1}'].values) for k in range(3))
fig, axs = plt.subplots(1, 3, figsize=(3.0, 1.05), sharey=True)
for k, (f, ax) in enumerate(zip(fenvs, axs)):
    ax.plot(f.x, (f.y - f.y.min()) / h_in, color=LCOL[k], lw=2)
    xf, yf = fits[f'x.env_rast_{k + 1}'].values, fits[f'y.env_rast_{k + 1}'].values
    ax.plot(xf, (yf - yf.min()) / h_fit, color=DARK, lw=1, ls=':')
    ax.set_xticks([]); ax.set_yticks([])
    trim(ax)
save(fig, 'gdm_fit')
rgb = np.moveaxis(np.asarray(sim.gdm_pca_rast.values)[:3], 0, -1)
rgb = (rgb - np.nanmin(rgb, axis=(0, 1))) / np.ptp(rgb, axis=(0, 1))
fig, ax = plt.subplots(figsize=(1.3, 1.3))
ax.imshow(np.clip(rgb, 0, 1), interpolation='nearest')
bare(ax)
save(fig, 'gdm_rgb')
print('species shown in P map:', sp, '; images in', OUT)
