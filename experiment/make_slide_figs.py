"""
รัน swissroll_vae.py ซ้ำ (seed เดิม ผลเดิม) เพื่อเอาข้อมูลและโมเดล แล้วเซฟรูปแยกลง ../slides-figs/
Run:  python make_slide_figs.py
"""
import os
import runpy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
G = runpy.run_path(os.path.join(HERE, "swissroll_vae.py"))  # ได้ store, results, anom, ...
store, results = G["store"], G["results"]
INK, BLUE, ORANGE, GREY = G["INK"], G["BLUE"], G["ORANGE"], G["GREY"]
PART_COL, PART_NAME = G["PART_COL"], G["PART_NAME"]

OUT = os.path.join(HERE, "..", "slides-figs")
os.makedirs(OUT, exist_ok=True)
WHITE = "#FFFFFF"
plt.rcParams.update({"font.family": "Tahoma", "font.size": 16,
                     "figure.facecolor": WHITE, "savefig.facecolor": WHITE,
                     "axes.facecolor": WHITE})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("saved", name)


def ax3d(fig, title=None):
    a = fig.add_subplot(111, projection="3d")
    if title:
        a.set_title(title, color=INK, fontsize=20, pad=0)
    for ax in (a.xaxis, a.yaxis, a.zaxis):
        ax.set_pane_color((0.97, 0.97, 0.96, 1))
    a.tick_params(labelsize=10)
    return a


sw, sm = store["swiss"], store["smiley"]
VIEW = {"swiss": (12, -70), "smiley": (55, -90)}

# ---------- 1) ข้อมูล 3 มิติ แยกรูป
fig = plt.figure(figsize=(7.5, 6.5))
a = ax3d(fig)
a.scatter(*sw["x"].T, c=sw["label"], cmap="viridis", s=6)
a.view_init(*VIEW["swiss"])
save(fig, "swiss_3d.png")

fig = plt.figure(figsize=(7.5, 6.5))
a = ax3d(fig)
for k in range(4):
    m = sm["label"] == k
    a.scatter(*sm["x"][m].T, c=PART_COL[k], s=6, label=PART_NAME[k])
a.view_init(*VIEW["smiley"])
a.legend(loc="upper left", fontsize=15, markerscale=4, frameon=False)
save(fig, "smiley_3d.png")

# ---------- 2) คำตอบในอุดมคติ: ม้วนที่ถูกคลี่เป็นแผ่น (แกนนอน = ตำแหน่งตามม้วน t, แกนตั้ง = ความกว้าง y)
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(sw["label"], sw["x"][:, 1], c=sw["label"], cmap="viridis", s=6)
ax.set_xlabel("ตำแหน่งตามความยาวม้วน (t)")
ax.set_ylabel("ความกว้างของม้วน")
ax.set_title("ถ้าคลี่ม้วนสำเร็จ: ได้แผ่นเรียบ สีไล่ต่อเนื่อง", color=INK, fontsize=19)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
save(fig, "unroll_ideal.png")

# ---------- 3) latent แยกรูป AE / VAE
for name in ("swiss", "smiley"):
    for mname in ("AE", "VAE"):
        z = store[(name, mname)]["z"]
        lab = store[name]["label"]
        fig, ax = plt.subplots(figsize=(7, 6.2))
        if name == "swiss":
            ax.scatter(z[:, 0], z[:, 1], c=lab, cmap="viridis", s=7)
        else:
            for k in range(4):
                m = lab == k
                ax.scatter(z[m, 0], z[m, 1], c=PART_COL[k], s=7, label=PART_NAME[k])
            ax.legend(fontsize=14, markerscale=4, frameon=False, ncol=4,
                      loc="upper center", bbox_to_anchor=(0.5, -0.12))
        ax.set_title(f"{mname}: latent 2 มิติ", color=INK, fontsize=21)
        ax.set_xlabel("z₁")
        ax.set_ylabel("z₂")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        save(fig, f"latent_{name}_{mname}.png")

# ---------- 4) ผลของ KL: latent VAE ทับวงกลม N(0, I)
z = store[("swiss", "VAE")]["z"]
fig, ax = plt.subplots(figsize=(7, 6.2))
ax.scatter(z[:, 0], z[:, 1], c=sw["label"], cmap="viridis", s=7)
for r, ls in ((1, "-"), (2, "--")):
    ax.add_patch(Circle((0, 0), r, fill=False, ec=ORANGE, lw=2.5, ls=ls,
                        label="N(0, I) ที่ KL ดึงเข้าหา" if r == 1 else None))
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=15)
ax.set_aspect("equal")
ax.set_xlim(-3, 3)
ax.set_ylim(-3, 3)
ax.set_title("KL บีบ latent ให้อยู่ในวงกลม\nม้วนยาวจึงถูกตัดเป็นกลีบ", color=INK, fontsize=19)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
save(fig, "kl_effect.png")

# ---------- 5) ข้อมูลที่สุ่มสร้าง แยกรูป
for name in ("swiss", "smiley"):
    for mname in ("AE", "VAE"):
        fig = plt.figure(figsize=(7.5, 6.5))
        a = ax3d(fig, f"{mname}: สุ่มสร้าง (ส้ม) เทียบของจริง (เทา)")
        a.scatter(*store[name]["x"].T, c=GREY, s=3, alpha=0.3)
        a.scatter(*store[(name, mname)]["gen"][:1500].T, c=ORANGE, s=6)
        a.view_init(*VIEW[name])
        save(fig, f"gen_{name}_{mname}.png")

# ---------- 6) จุดผิดปกติใน 3 มิติ ระบายสีตาม error
nt, an = G["normal_test"], G["anom"]
e_n, e_a = G["e_norm"], G["e_anom"]
# มองจากด้านข้างของม้วน (แกน x กับ z) จะเห็นเป็นเกลียว จุดผิดปกติอยู่ในช่องว่างระหว่างเกลียว
fig, ax = plt.subplots(figsize=(8, 6.8))
ax.scatter(sw["x"][:, 0], sw["x"][:, 2], c="#C9D6E8", s=6, label="ข้อมูลปกติ (ม้วน)")
vmax = np.percentile(np.r_[e_n, e_a], 95)
ax.scatter(nt[:, 0], nt[:, 2], c=np.clip(e_n, 0, vmax), cmap="plasma", vmin=0, vmax=vmax, s=22,
           marker="o", label="จุดทดสอบบนม้วน")
sc = ax.scatter(an[:, 0], an[:, 2], c=np.clip(e_a, 0, vmax), cmap="plasma", vmin=0, vmax=vmax,
                s=42, marker="X", label="จุดผิดปกตินอกม้วน")
cb = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.02)
cb.set_label("reconstruction error")
ax.set_aspect("equal")
ax.set_title("มองม้วนจากด้านข้าง: จุดนอกม้วน (X) มี error สูง", color=INK, fontsize=18)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False, fontsize=12,
          markerscale=1.3)
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
save(fig, "anomaly_3d.png")

# ---------- 7) แผนภาพโมเดล AE / VAE
fig, axes = plt.subplots(2, 1, figsize=(12, 5.6))


def box(ax, x, y, w, h, text, fc, tc=WHITE, fs=19):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs)


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=18,
                                 color="#4A5568", lw=1.8))


for ax, kind in zip(axes, ("AE", "VAE")):
    ax.set_xlim(-0.1, 13.3)
    ax.set_ylim(0, 3)
    ax.axis("off")
    ax.text(0, 2.75, "Autoencoder (AE)" if kind == "AE" else "Variational Autoencoder (VAE)",
            fontsize=21, color=INK, weight="bold")
    y = 0.9
    box(ax, 0.0, y, 1.4, 1.1, "ข้อมูล\n3 มิติ", "#E6EBF2", INK)
    arrow(ax, 1.45, 2.0, y + 0.55)
    box(ax, 2.05, y, 2.3, 1.1, "Encoder\n3→128→128", BLUE)
    arrow(ax, 4.4, 4.95, y + 0.55)
    if kind == "AE":
        box(ax, 5.0, y, 2.4, 1.1, "latent z\n2 มิติ", ORANGE)
        x_dec = 8.0
        arrow(ax, 7.45, x_dec - 0.05, y + 0.55)
    else:
        box(ax, 5.0, y + 0.6, 1.2, 0.55, "μ", ORANGE, fs=15)
        box(ax, 5.0, y - 0.05, 1.2, 0.55, "σ", ORANGE, fs=15)
        arrow(ax, 6.25, 6.75, y + 0.55)
        box(ax, 6.8, y, 1.5, 1.1, "สุ่ม z\n= μ + σ·ε", "#C2410C", fs=17)
        ax.text(5.6, y - 0.45, "+ KL: ดึงให้เป็น N(0, I)", ha="center", color="#A84E14", fontsize=17)
        x_dec = 8.9
        arrow(ax, 8.35, x_dec - 0.05, y + 0.55)
    box(ax, x_dec, y, 2.3, 1.1, "Decoder\n128→128→3", BLUE)
    arrow(ax, x_dec + 2.35, x_dec + 2.85, y + 0.55)
    box(ax, x_dec + 2.9, y, 1.2, 1.1, "สร้าง\nกลับ", "#E6EBF2", INK)
fig.tight_layout()
save(fig, "model_ae_vae.png")
print("done ->", os.path.abspath(OUT))
