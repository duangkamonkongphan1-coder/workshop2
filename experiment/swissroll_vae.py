"""Workshop 2: Swiss roll / smiley face -> AE & VAE latent 2D -> sample -> measure.

Run:  python swissroll_vae.py   (saves figures + metrics.json into ./results)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.datasets import make_swiss_roll
from sklearn.manifold import trustworthiness
from sklearn.metrics import roc_auc_score

SEED = 0
N = 3000
LATENT = 2
EPOCHS = 400
BETA = 0.1  # KL weight of the VAE
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)

INK, BLUE, ORANGE, GREY, PAPER = "#14213D", "#2F5D8C", "#E8893F", "#9AA3AF", "#F7F5F0"
plt.rcParams.update({
    "font.family": "Tahoma", "font.size": 13, "axes.edgecolor": "#C9CED6",
    "axes.labelcolor": INK, "xtick.color": "#4A5568", "ytick.color": "#4A5568",
    "figure.facecolor": PAPER, "axes.facecolor": "#FBFBF8", "savefig.facecolor": PAPER,
})


# ---------------------------------------------------------------- data
def swiss_roll(n, seed):
    x, t = make_swiss_roll(n_samples=n, noise=0.3, random_state=seed)
    return x.astype(np.float32), t


def smiley(n, seed):
    """2D smiley face (outline, 2 eyes, mouth) lifted onto a curved 3D surface."""
    r = np.random.default_rng(seed)
    parts = r.choice(4, size=n, p=[0.45, 0.12, 0.12, 0.31])
    pts = np.zeros((n, 2))
    for k in range(n):
        if parts[k] == 0:  # face outline
            a = r.uniform(0, 2 * np.pi)
            pts[k] = [np.cos(a), np.sin(a)]
        elif parts[k] in (1, 2):  # eyes
            cx = -0.35 if parts[k] == 1 else 0.35
            pts[k] = [cx, 0.35] + r.normal(0, 0.06, 2)
        else:  # mouth arc
            a = r.uniform(np.radians(200), np.radians(340))
            pts[k] = [0.55 * np.cos(a), 0.55 * np.sin(a) - 0.05]
    pts += r.normal(0, 0.03, pts.shape)
    z = 0.4 * np.sin(1.5 * pts[:, 0]) + r.normal(0, 0.03, n)
    x3 = np.column_stack([pts[:, 0] * 10, pts[:, 1] * 10, z * 10])
    return x3.astype(np.float32), parts


# ---------------------------------------------------------------- models
def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, o))


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.dec = mlp(3, LATENT), mlp(LATENT, 3)

    def encode(self, x):
        return self.enc(x)

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z, None


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.dec = mlp(3, 2 * LATENT), mlp(LATENT, 3)

    def encode(self, x):
        return self.enc(x)[:, :LATENT]

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = h[:, :LATENT], h[:, LATENT:]
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        return self.dec(z), mu, kl


def train(model, x):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    xt = torch.tensor(x)
    for _ in range(EPOCHS):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 256):
            b = xt[perm[i:i + 256]]
            rec, _, kl = model(b)
            loss = ((rec - b) ** 2).sum(1).mean()
            if kl is not None:
                loss = loss + BETA * kl.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


# ---------------------------------------------------------------- metrics
def chamfer(a, b):
    da, _ = cKDTree(b).query(a)
    db, _ = cKDTree(a).query(b)
    return float(da.mean() + db.mean()) / 2


def mmd_rbf(a, b, m=1000):
    a, b = a[rng.choice(len(a), m, replace=False)], b[rng.choice(len(b), m, replace=False)]
    xy = np.vstack([a, b])
    d2 = ((xy[:, None] - xy[None]) ** 2).sum(-1)
    s = np.median(d2[d2 > 0])
    k = np.exp(-d2 / s)
    kaa, kbb, kab = k[:m, :m], k[m:, m:], k[:m, m:]
    return float(kaa.mean() + kbb.mean() - 2 * kab.mean())


def on_manifold(real, gen):
    """% of generated points closer to the data than the 95th pct of real-to-real NN distance."""
    tree = cKDTree(real)
    thr = np.percentile(tree.query(real, k=2)[0][:, 1], 95)
    return float((tree.query(gen)[0] <= thr).mean() * 100)


def norm(x, mu, sd):
    return (x - mu) / sd


# ---------------------------------------------------------------- run
results = {}
store = {}
for name, maker in [("swiss", swiss_roll), ("smiley", smiley)]:
    x, label = maker(N, SEED)
    x_new, _ = maker(N, SEED + 1)  # fresh real sample = best-possible baseline
    mu, sd = x.mean(0), x.std(0)
    xn = norm(x, mu, sd)
    res = {}
    for mname, cls in [("AE", AE), ("VAE", VAE)]:
        torch.manual_seed(SEED)
        model = train(cls(), xn)
        model.eval()
        with torch.no_grad():
            xt = torch.tensor(xn)
            z = model.encode(xt).numpy()
            rec = model.dec(torch.tensor(z)).numpy()
            if mname == "VAE":
                zs = np.random.default_rng(SEED).normal(size=(N, LATENT)).astype(np.float32)
            else:  # AE has no prior: sample a Gaussian fitted to its latent codes
                zs = np.random.default_rng(SEED).multivariate_normal(z.mean(0), np.cov(z.T), N).astype(np.float32)
            gen = model.dec(torch.tensor(zs)).numpy() * sd + mu
        sub = rng.choice(N, 1500, replace=False)
        r = {
            "recon_mse": float(((rec - xn) ** 2).sum(1).mean()),
            "trustworthiness": float(trustworthiness(xn[sub], z[sub], n_neighbors=10)),
            "chamfer": chamfer(x, gen),
            "mmd": mmd_rbf(x, gen),
            "on_manifold_pct": on_manifold(x, gen),
        }
        if name == "swiss":
            r["spearman_t"] = float(max(abs(spearmanr(z[:, i], label)[0]) for i in range(LATENT)))
        res[mname] = r
        store[(name, mname)] = dict(z=z, gen=gen, model=model, mu=mu, sd=sd)
    res["baseline_real"] = {"chamfer": chamfer(x, x_new), "mmd": mmd_rbf(x, x_new),
                            "on_manifold_pct": on_manifold(x, x_new)}
    results[name] = res
    store[name] = dict(x=x, label=label)

# anomaly bonus: off-manifold points scored by AE reconstruction error (Swiss roll)
x, _ = store["swiss"]["x"], None
s = store[("swiss", "AE")]
lo, hi = x.min(0), x.max(0)
cand = rng.uniform(lo, hi, size=(20000, 3)).astype(np.float32)
dist = cKDTree(x).query(cand)[0]
anom = cand[dist > 3.0][:300]
normal_test, _ = swiss_roll(300, SEED + 2)
with torch.no_grad():
    def err(p):
        pn = torch.tensor(norm(p, s["mu"], s["sd"]))
        rec, _, _ = s["model"](pn)
        return ((rec - pn) ** 2).sum(1).numpy()
    e_norm, e_anom = err(normal_test), err(anom)
auroc = roc_auc_score(np.r_[np.zeros(len(e_norm)), np.ones(len(e_anom))], np.r_[e_norm, e_anom])
results["anomaly_swiss_AE"] = {"auroc": float(auroc), "n_normal": len(e_norm), "n_anomaly": len(e_anom)}

with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))


# ---------------------------------------------------------------- figures
def ax3d(fig, pos, title):
    a = fig.add_subplot(pos, projection="3d")
    a.set_title(title, color=INK, fontsize=16, pad=6)
    a.xaxis.set_pane_color((0.98, 0.98, 0.97, 1))
    a.yaxis.set_pane_color((0.98, 0.98, 0.97, 1))
    a.zaxis.set_pane_color((0.98, 0.98, 0.97, 1))
    a.tick_params(labelsize=9)
    return a


PART_COL = np.array([BLUE, ORANGE, "#C2410C", "#6B8E23"])
PART_NAME = ["ขอบหน้า", "ตาซ้าย", "ตาขวา", "ปาก"]

# 1) data
fig = plt.figure(figsize=(15, 6.2))
sw, sm = store["swiss"], store["smiley"]
a = ax3d(fig, 121, "Swiss roll 3 มิติ (สี = ตำแหน่งตามม้วน)")
a.scatter(*sw["x"].T, c=sw["label"], cmap="viridis", s=4)
a.view_init(12, -70)
a = ax3d(fig, 122, "หน้ายิ้มบนพื้นผิวโค้ง 3 มิติ")
for k in range(4):
    m = sm["label"] == k
    a.scatter(*sm["x"][m].T, c=PART_COL[k], s=4, label=PART_NAME[k])
a.view_init(55, -90)
a.legend(loc="upper left", fontsize=11, markerscale=3, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_data.png"), dpi=110)
plt.close(fig)

# 2) latent spaces
for name, colour, fname in [("swiss", "t", "fig2_latent_swiss.png"), ("smiley", "part", "fig3_latent_smiley.png")]:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    for ax, mname in zip(axes, ["AE", "VAE"]):
        z = store[(name, mname)]["z"]
        lab = store[name]["label"]
        if colour == "t":
            ax.scatter(z[:, 0], z[:, 1], c=lab, cmap="viridis", s=5)
        else:
            for k in range(4):
                m = lab == k
                ax.scatter(z[m, 0], z[m, 1], c=PART_COL[k], s=5, label=PART_NAME[k])
            ax.legend(fontsize=11, markerscale=3, frameon=False)
        r = results[name][mname]
        sub = f"trustworthiness {r['trustworthiness']:.3f}"
        if "spearman_t" in r:
            sub += f" · |ρ| กับตำแหน่งม้วน {r['spearman_t']:.2f}"
        ax.set_title(f"{mname}: latent 2 มิติ\n{sub}", color=INK, fontsize=15)
        ax.set_xlabel("z₁")
        ax.set_ylabel("z₂")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=110)
    plt.close(fig)

# 3) generated vs real
for name, fname, view in [("swiss", "fig4_gen_swiss.png", (12, -70)), ("smiley", "fig5_gen_smiley.png", (55, -90))]:
    fig = plt.figure(figsize=(15, 6.2))
    for i, mname in enumerate(["AE", "VAE"]):
        a = ax3d(fig, 121 + i, f"{mname}: ข้อมูลที่สุ่มสร้าง (ส้ม) เทียบข้อมูลจริง (เทา)")
        a.scatter(*store[name]["x"].T, c=GREY, s=2, alpha=0.35)
        a.scatter(*store[(name, mname)]["gen"][:1500].T, c=ORANGE, s=4)
        a.view_init(*view)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=110)
    plt.close(fig)

# 4) anomaly histogram
fig, ax = plt.subplots(figsize=(12, 5.4))
bins = np.linspace(0, np.percentile(np.r_[e_norm, e_anom], 99), 50)
ax.hist(e_norm, bins=bins, color=BLUE, alpha=0.85, label="จุดปกติ (บนม้วน)")
ax.hist(e_anom, bins=bins, color=ORANGE, alpha=0.85, label="จุดผิดปกติ (นอกม้วน)")
ax.set_xlabel("reconstruction error ของ AE")
ax.set_ylabel("จำนวนจุด")
ax.set_title(f"ใช้ error แยกจุดผิดปกติ: AUROC = {auroc:.3f}", color=INK, fontsize=16)
ax.legend(frameon=False, fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig6_anomaly.png"), dpi=110)
plt.close(fig)
print("saved figures to", OUT)
