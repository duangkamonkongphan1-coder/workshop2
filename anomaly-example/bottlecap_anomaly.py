"""
ตัวอย่าง: ใช้ Generative Model (Autoencoder) ตรวจฝาขวดเสียบนสายพานโรงงาน
=====================================================================

แนวคิดในประโยคเดียว:
    "สอนโมเดลให้วาดฝาขวดดีอย่างเดียว  ถ้าเจอฝาเสีย มันจะวาดกลับออกมาเป็นฝาดี
     จุดที่ภาพจริงกับภาพที่วาดกลับต่างกัน = จุดที่เสีย"

วิธีรัน:
    python bottlecap_anomaly.py
    (ได้รูปและ metrics.json ในโฟลเดอร์ results/  ใช้ CPU ได้ ไม่กี่นาที)

โค้ดแบ่ง 6 ส่วน:
    ส่วนที่ 1  สร้างข้อมูลภาพฝาขวด (ดี / เสีย 4 แบบ)
    ส่วนที่ 2  สร้างโมเดล Autoencoder
    ส่วนที่ 3  train ด้วยภาพฝาดีเท่านั้น
    ส่วนที่ 4  ให้คะแนนความผิดปกติ
    ส่วนที่ 5  ตั้งเกณฑ์ตัดสิน ดี/เสีย และวัดผล
    ส่วนที่ 6  วาดรูปผลลัพธ์
"""
import json
import os

import matplotlib

matplotlib.use("Agg")  # วาดรูปลงไฟล์ ไม่ต้องเปิดหน้าต่าง
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, roc_auc_score

# ---------- ค่าตั้งต้น ----------
SEED = 0          # ล็อกการสุ่ม ให้รันกี่ครั้งก็ได้ผลเท่าเดิม
IMG = 64          # ภาพขนาด 64x64 พิกเซล
N_TRAIN = 800     # ภาพฝาดีที่ใช้ train
N_VAL = 200       # ภาพฝาดีที่ใช้ตั้งเกณฑ์
N_TEST_GOOD = 200 # ภาพฝาดีที่ใช้ทดสอบ
N_TEST_BAD = 50   # ภาพฝาเสีย "ต่อแบบ" ที่ใช้ทดสอบ
EPOCHS = 60
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)

# =====================================================================
# ส่วนที่ 1  สร้างข้อมูลภาพฝาขวด
# ---------------------------------------------------------------------
# ในงานจริงจะถ่ายภาพจากกล้องบนสายพาน  ที่นี่จำลองขึ้นเองเพื่อไม่ต้องโหลด dataset
# ภาพเป็นขาวดำ ค่าพิกเซล 0 (ดำ) ถึง 1 (ขาว)
# =====================================================================
yy, xx = np.mgrid[0:IMG, 0:IMG]  # พิกัด (แถว, คอลัมน์) ของทุกพิกเซล


def make_good_cap():
    """วาดฝาขวดดี 1 ใบ: วงกลมสว่าง + ฟันหยักรอบขอบ + วงด้านใน
    ใส่ความต่างเล็กน้อยแบบของจริง (ตำแหน่ง แสง noise) ให้โมเดลไม่ได้จำภาพเดียว"""
    cx = 32 + rng.uniform(-2, 2)            # จุดศูนย์กลางขยับเล็กน้อย
    cy = 32 + rng.uniform(-2, 2)
    r = np.hypot(xx - cx, yy - cy)          # ระยะของแต่ละพิกเซลจากศูนย์กลาง
    ang = np.arctan2(yy - cy, xx - cx)      # มุมของแต่ละพิกเซล
    edge = 24 + 0.8 * np.sin(24 * ang)      # ขอบหยัก 24 ฟัน
    bright = rng.uniform(0.75, 0.9)         # แสงแต่ละภาพต่างกันเล็กน้อย
    soft = lambda d: 1 / (1 + np.exp(-d / 0.6))  # ขอบนุ่มแบบภาพถ่ายจริง ไม่ใช่ขั้นบันได
    disc = soft(edge - r)                   # 1 = อยู่บนฝา, 0 = พื้นหลัง
    ring = soft(1.2 - np.abs(r - 15))       # วงด้านใน
    img = 0.12 + (bright - 0.12) * disc - 0.25 * ring  # พื้นหลังเข้ม + ตัวฝา + วงใน
    img += rng.normal(0, 0.02, img.shape)   # noise จากกล้อง
    return np.clip(img, 0, 1).astype(np.float32), (cx, cy)


def add_defect(img, center, kind):
    """ใส่ตำหนิ 4 แบบลงบนฝาดี  คืนค่า (ภาพเสีย, mask ตำแหน่งที่เสีย)"""
    img = img.copy()
    cx, cy = center
    mask = np.zeros_like(img, dtype=bool)
    # สุ่มตำแหน่งตำหนิให้อยู่บนตัวฝา
    a = rng.uniform(0, 2 * np.pi)
    d = rng.uniform(4, 13)
    px, py = cx + d * np.cos(a), cy + d * np.sin(a)

    if kind == "scratch":   # รอยขีด: เส้นตรงสีเข้ม
        t = rng.uniform(0, np.pi)
        dist = np.abs((xx - px) * np.sin(t) - (yy - py) * np.cos(t))
        along = np.abs((xx - px) * np.cos(t) + (yy - py) * np.sin(t))
        mask = (dist < 0.9) & (along < 9)
        img[mask] -= 0.45
    elif kind == "dent":    # รอยบุบ/รู: จุดกลมสีดำ
        mask = np.hypot(xx - px, yy - py) < 3.0
        img[mask] = 0.15
    elif kind == "crack":   # รอยร้าว: เส้นหยักจากขอบเข้ามา
        t = a
        for s in np.linspace(10, 24, 30):
            t += rng.normal(0, 0.08)
            x0, y0 = cx + s * np.cos(t), cy + s * np.sin(t)
            mask |= np.hypot(xx - x0, yy - y0) < 1.0
        img[mask] = 0.2
    elif kind == "chip":    # ขอบแหว่ง: กัดขอบฝาหายไปหนึ่งคำ
        ex, ey = cx + 25 * np.cos(a), cy + 25 * np.sin(a)
        mask = (np.hypot(xx - ex, yy - ey) < 6.0) & (np.hypot(xx - cx, yy - cy) < 26)
        img[mask] = 0.12  # กลายเป็นสีพื้นหลัง
    return np.clip(img, 0, 1).astype(np.float32), mask


DEFECTS = ["scratch", "dent", "crack", "chip"]
DEFECT_TH = {"scratch": "รอยขีด", "dent": "รอยบุบ", "crack": "รอยร้าว", "chip": "ขอบแหว่ง"}

train = np.stack([make_good_cap()[0] for _ in range(N_TRAIN)])
val = np.stack([make_good_cap()[0] for _ in range(N_VAL)])
test_imgs, test_labels, test_kinds, test_masks = [], [], [], []
for _ in range(N_TEST_GOOD):
    im, _ = make_good_cap()
    test_imgs.append(im); test_labels.append(0); test_kinds.append("good")
    test_masks.append(np.zeros_like(im, dtype=bool))
for k in DEFECTS:
    for _ in range(N_TEST_BAD):
        im, c = make_good_cap()
        bad, m = add_defect(im, c, k)
        test_imgs.append(bad); test_labels.append(1); test_kinds.append(k)
        test_masks.append(m)
test_imgs = np.stack(test_imgs)
test_labels = np.array(test_labels)
print(f"ข้อมูล: train {len(train)} (ดีล้วน) | val {len(val)} | test {len(test_imgs)} "
      f"(ดี {N_TEST_GOOD}, เสีย {N_TEST_BAD * len(DEFECTS)})")

# =====================================================================
# ส่วนที่ 2  โมเดล Autoencoder
# ---------------------------------------------------------------------
# Encoder : บีบภาพ 64x64 (4,096 ตัวเลข) ให้เหลือรหัสสั้นๆ 32 ตัวเลข (latent)
# Decoder : เอารหัส 32 ตัวเลข วาดกลับเป็นภาพ 64x64
# เพราะรหัสสั้นมาก โมเดลจึงต้องจำแค่ "หน้าตาทั่วไปของฝาดี"
# รายละเอียดแปลกๆ อย่างรอยขีดจะไม่มีที่เก็บ จึงหายไปตอนวาดกลับ
# =====================================================================
class AutoEncoder(nn.Module):
    def __init__(self, latent=32):
        super().__init__()
        self.encoder = nn.Sequential(                       # 1x64x64
            nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(),            # -> 32x32x32
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),           # -> 64x16x16
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),          # -> 128x8x8
            nn.Flatten(), nn.Linear(128 * 8 * 8, latent),    # -> 32 ตัวเลข
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, 128 * 8 * 8), nn.ReLU(),
            nn.Unflatten(1, (128, 8, 8)),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(), # -> 64x16x16
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),  # -> 32x32x32
            nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid() # -> 1x64x64 (0..1)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


model = AutoEncoder()

# =====================================================================
# ส่วนที่ 3  Train ด้วยภาพฝาดีเท่านั้น
# ---------------------------------------------------------------------
# เป้าหมาย: ภาพที่วาดกลับต้องเหมือนภาพที่ใส่เข้าไปที่สุด (loss = MSE)
# จุดสำคัญ: ไม่เคยให้โมเดลเห็นฝาเสียเลย (ในโรงงานจริงฝาเสียหายาก)
# =====================================================================
X = torch.from_numpy(train).unsqueeze(1)  # รูปทรง (N, 1, 64, 64)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
for epoch in range(1, EPOCHS + 1):
    perm = torch.randperm(len(X))
    total = 0.0
    for i in range(0, len(X), 64):              # ทีละ 64 ภาพ (mini-batch)
        batch = X[perm[i:i + 64]]
        loss = loss_fn(model(batch), batch)     # วาดกลับแล้วเทียบกับของจริง
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item() * len(batch)
    if epoch % 10 == 0 or epoch == 1:
        print(f"epoch {epoch:3d}  loss {total / len(X):.5f}")

# =====================================================================
# ส่วนที่ 4  ให้คะแนนความผิดปกติ
# ---------------------------------------------------------------------
# error map  = (ภาพจริง - ภาพที่วาดกลับ)^2  ทีละพิกเซล  -> บอก "ตรงไหนต่าง"
# คะแนน      = ค่าเฉลี่ยของ 1% พิกเซลที่ต่างมากที่สุด     -> บอก "ภาพนี้แปลกแค่ไหน"
# ทำไมไม่ใช้ค่าเฉลี่ยทั้งภาพ: รอยเสียเล็กนิดเดียว ถ้าเฉลี่ยทั้งภาพจะถูกกลบจนมองไม่เห็น
# =====================================================================
@torch.no_grad()
def score(images):
    model.eval()
    x = torch.from_numpy(images).unsqueeze(1)
    recon = model(x)
    err = ((x - recon) ** 2).squeeze(1).numpy()           # error map
    flat = err.reshape(len(err), -1)
    k = max(1, int(0.01 * flat.shape[1]))                  # 1% = 40 พิกเซล
    top = np.sort(flat, axis=1)[:, -k:]
    return top.mean(axis=1), recon.squeeze(1).numpy(), err


val_scores, _, _ = score(val)
test_scores, test_recon, test_err = score(test_imgs)

# =====================================================================
# ส่วนที่ 5  ตั้งเกณฑ์และวัดผล
# ---------------------------------------------------------------------
# เกณฑ์ = คะแนนที่ฝาดี 99% ไม่เกิน (ดูจากชุด val ซึ่งเป็นฝาดีล้วน)
# คะแนนสูงกว่าเกณฑ์ -> "เสีย"   ต่ำกว่า -> "ดี"
# AUROC = โอกาสที่ฝาเสียได้คะแนนสูงกว่าฝาดี (1.0 = แยกได้สมบูรณ์, 0.5 = เดาสุ่ม)
# =====================================================================
threshold = float(np.percentile(val_scores, 99))
pred = (test_scores > threshold).astype(int)
auroc = roc_auc_score(test_labels, test_scores)
cm = confusion_matrix(test_labels, pred)
kinds = np.array(test_kinds)
per_kind = {k: float((pred[kinds == k] == 1).mean()) for k in DEFECTS}
false_alarm = float((pred[kinds == "good"] == 1).mean())

metrics = {
    "auroc": float(auroc),
    "threshold": threshold,
    "detect_rate_per_defect": per_kind,
    "false_alarm_rate_good": false_alarm,
    "confusion_matrix [[good->good, good->bad],[bad->good, bad->bad]]": cm.tolist(),
}
with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2, ensure_ascii=False)
print(f"AUROC {auroc:.3f} | เกณฑ์ {threshold:.4f} | ฝาดีถูกแจ้งผิด {false_alarm:.1%}")
for k in DEFECTS:
    print(f"  ตรวจเจอ{DEFECT_TH[k]:<8} {per_kind[k]:.0%}")

# =====================================================================
# ส่วนที่ 6  วาดรูปผลลัพธ์
# =====================================================================
plt.rcParams["font.family"] = ["Tahoma", "Leelawadee UI", "DejaVu Sans"]  # ฟอนต์ไทยบน Windows
GOOD_C, BAD_C = "#2F5D8C", "#E8893F"

# รูป 1: ฝาดี vs ฝาเสีย 4 แบบ
fig, axes = plt.subplots(2, 5, figsize=(12, 5.4))
for j in range(5):
    axes[0, j].imshow(test_imgs[j], cmap="gray", vmin=0, vmax=1)
    axes[0, j].set_title("ฝาดี", color=GOOD_C, fontsize=13)
for j, k in enumerate(["good"] + DEFECTS):
    idx = 5 if k == "good" else np.where(kinds == k)[0][0]  # ภาพแรกของแต่ละแบบ
    axes[1, j].imshow(test_imgs[idx], cmap="gray", vmin=0, vmax=1)
    axes[1, j].set_title("ฝาดี" if k == "good" else DEFECT_TH[k],
                         color=GOOD_C if k == "good" else BAD_C, fontsize=13)
for a in axes.ravel():
    a.axis("off")
fig.suptitle("ข้อมูล: train ด้วยฝาดีเท่านั้น  ทดสอบกับฝาเสีย 4 แบบ", fontsize=15)
fig.tight_layout(); fig.subplots_adjust(hspace=0.22)
fig.savefig(os.path.join(OUT, "1_samples.png"), dpi=130); plt.close(fig)

# รูป 2: ภาพจริง -> ภาพที่โมเดลวาดกลับ -> heatmap ตำแหน่งที่ต่าง
rows = ["good"] + DEFECTS
fig, axes = plt.subplots(len(rows), 3, figsize=(8.4, 2.7 * len(rows)))
for i, k in enumerate(rows):
    idx = np.where(kinds == k)[0][0]
    name = "ฝาดี" if k == "good" else DEFECT_TH[k]
    verdict = "เสีย" if pred[idx] else "ดี"
    axes[i, 0].imshow(test_imgs[idx], cmap="gray", vmin=0, vmax=1)
    axes[i, 0].set_ylabel(name, fontsize=14, color=GOOD_C if k == "good" else BAD_C)
    axes[i, 1].imshow(test_recon[idx], cmap="gray", vmin=0, vmax=1)
    axes[i, 2].imshow(test_imgs[idx], cmap="gray", vmin=0, vmax=1)
    axes[i, 2].imshow(test_err[idx], cmap="hot", alpha=0.65, vmin=0, vmax=0.4)
    axes[i, 2].set_xlabel(f"คะแนน {test_scores[idx]:.3f} → ทายว่า{verdict}", fontsize=11)
    for a in axes[i]:
        a.set_xticks([]); a.set_yticks([])
for j, t in enumerate(["1) ภาพจริง", "2) โมเดลวาดกลับ", "3) จุดที่ต่าง (heatmap)"]):
    axes[0, j].set_title(t, fontsize=13)
fig.suptitle("โมเดลวาดได้แค่ฝาดี → ตำหนิหายไปในภาพที่วาดกลับ → heatmap ชี้จุดเสีย",
             fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "2_heatmap.png"), dpi=130); plt.close(fig)

# รูป 2 แบบแยกทีละแถว (ไว้ใส่สไลด์ให้รูปใหญ่)
for k in rows:
    idx = np.where(kinds == k)[0][0]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.3))
    axes[0].imshow(test_imgs[idx], cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(test_recon[idx], cmap="gray", vmin=0, vmax=1)
    axes[2].imshow(test_imgs[idx], cmap="gray", vmin=0, vmax=1)
    axes[2].imshow(test_err[idx], cmap="hot", alpha=0.65, vmin=0, vmax=0.4)
    for a, t in zip(axes, ["ภาพจริง", "โมเดลวาดกลับ", "จุดที่ต่าง"]):
        a.set_title(t, fontsize=14); a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"row_{k}.png"), dpi=150); plt.close(fig)

# รูป 3: histogram คะแนน ฝาดี vs ฝาเสีย
fig, ax = plt.subplots(figsize=(9, 4.6))
bins = np.linspace(0, test_scores.max() * 1.05, 50)
ax.hist(test_scores[test_labels == 0], bins, color=GOOD_C, alpha=0.8, label="ฝาดี")
ax.hist(test_scores[test_labels == 1], bins, color=BAD_C, alpha=0.8, label="ฝาเสีย")
ax.axvline(threshold, color="#14213D", ls="--", lw=2)
ax.text(threshold, ax.get_ylim()[1] * 0.92, "  เกณฑ์ตัดสิน", fontsize=12)
ax.set_xlabel("คะแนนความผิดปกติ (ยิ่งมาก ยิ่งแปลก)", fontsize=12)
ax.set_ylabel("จำนวนภาพ", fontsize=12)
ax.set_title(f"คะแนนฝาดีกับฝาเสียแยกกันชัด  AUROC = {auroc:.3f}", fontsize=14)
ax.legend(fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "3_scores.png"), dpi=130); plt.close(fig)

# รูป 4: ตารางทายถูก/ผิด
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.imshow(cm, cmap="Blues")
for (r, c), v in np.ndenumerate(cm):
    ax.text(c, r, str(v), ha="center", va="center", fontsize=22,
            color="white" if v > cm.max() / 2 else "#14213D")
ax.set_xticks([0, 1], ["ทายว่าดี", "ทายว่าเสีย"], fontsize=12)
ax.set_yticks([0, 1], ["ของจริง: ดี", "ของจริง: เสีย"], fontsize=12)
ax.set_title("ผลการตรวจชุดทดสอบ", fontsize=14)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "4_confusion.png"), dpi=130); plt.close(fig)

print("บันทึกรูปไว้ที่", OUT)
