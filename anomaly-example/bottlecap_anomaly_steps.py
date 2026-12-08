"""ตรวจฝาขวดเสียด้วย Autoencoder: เวอร์ชันรันทีละขั้นใน VS Code

รัน:  py -3.12 bottlecap_anomaly_steps.py   (หรือกด ▶ Run ใน VS Code)
แต่ละขั้นจะเปิดหน้าต่างรูปขึ้นมา  ปิดหน้าต่างเพื่อไปขั้นถัดไป
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")   # ให้ภาษาไทยใน terminal แสดงถูก
except Exception:
    pass

def banner(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)

banner("ตรวจฝาขวดเสียด้วย Generative Model (Autoencoder)\nแนวคิด: สอนโมเดลให้วาดฝาดีอย่างเดียว ฝาเสียจะถูกวาดกลับเป็นฝาดี\nจุดที่ภาพจริงกับภาพที่วาดกลับต่างกัน = จุดที่เสีย\n\n>> แต่ละขั้นจะเปิดหน้าต่างรูป  ปิดหน้าต่างเพื่อไปขั้นถัดไป")

banner('ขั้นที่ 0: ตั้งค่า\nimport ไลบรารี, ล็อกการสุ่มให้ผลเหมือนเดิมทุกครั้ง, และตั้งฟอนต์ไทยให้กราฟ\n(บน Colab จะดาวน์โหลดฟอนต์ Sarabun ให้อัตโนมัติ)')

import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, roc_auc_score

SEED = 0
IMG = 64           # ภาพขนาด 64x64 พิกเซล
EPOCHS = 30        # จำนวนรอบ train (โชว์สด 30 รอบพอ)
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- ฟอนต์ไทยสำหรับกราฟ ----------
IN_COLAB = "google.colab" in sys.modules
def setup_thai_font():
    if IN_COLAB:
        path = "/content/Sarabun-Regular.ttf"
        url = "https://github.com/google/fonts/raw/main/ofl/sarabun/Sarabun-Regular.ttf"
        try:
            if not os.path.exists(path):
                import urllib.request
                urllib.request.urlretrieve(url, path)
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
        except Exception as e:
            print("โหลดฟอนต์ไทยไม่ได้ กราฟจะแสดงไทยเป็นกล่อง:", e)
    else:
        plt.rcParams["font.family"] = ["Tahoma", "Leelawadee UI", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
setup_thai_font()

GOOD_C, BAD_C, INK = "#2F5D8C", "#E8893F", "#14213D"
print("พร้อมแล้ว · ใช้", device, "· PyTorch", torch.__version__)

banner('ขั้นที่ 1: สร้างภาพฝาขวดดี\nในโรงงานจริงจะถ่ายภาพจากกล้องบนสายพาน ที่นี่ จำลองภาพขึ้นเอง จะได้ไม่ต้องโหลด dataset\n\nฝาดีแต่ละใบจะต่างกันเล็กน้อยเหมือนของจริง: ตำแหน่งขยับนิดหน่อย, แสงสว่างไม่เท่ากัน, มี noise จากกล้อง')

yy, xx = np.mgrid[0:IMG, 0:IMG]          # พิกัดของทุกพิกเซล

def make_good_cap():
    cx = 32 + rng.uniform(-2, 2)          # จุดศูนย์กลางขยับเล็กน้อย
    cy = 32 + rng.uniform(-2, 2)
    r = np.hypot(xx - cx, yy - cy)        # ระยะจากศูนย์กลาง
    ang = np.arctan2(yy - cy, xx - cx)    # มุม
    edge = 24 + 0.8 * np.sin(24 * ang)    # ขอบหยัก 24 ฟัน
    bright = rng.uniform(0.75, 0.9)       # แสงต่างกันเล็กน้อย
    soft = lambda d: 1 / (1 + np.exp(-d / 0.6))   # ขอบนุ่มแบบภาพถ่าย
    disc = soft(edge - r)                 # ตัวฝา
    ring = soft(1.2 - np.abs(r - 15))     # วงด้านใน
    img = 0.12 + (bright - 0.12) * disc - 0.25 * ring
    img += rng.normal(0, 0.02, img.shape) # noise จากกล้อง
    return np.clip(img, 0, 1).astype(np.float32), (cx, cy)

# ดูฝาดี 8 ใบ
fig, axes = plt.subplots(1, 8, figsize=(16, 2.6))
for a in axes:
    a.imshow(make_good_cap()[0], cmap="gray", vmin=0, vmax=1); a.axis("off")
fig.suptitle("ฝาขวดดี 8 ใบ: หน้าตาเหมือนกัน แต่ตำแหน่งและแสงต่างกันเล็กน้อย", fontsize=15)
plt.tight_layout(); plt.show()

banner('ขั้นที่ 2: ใส่ตำหนิ 4 แบบ\nสร้างฝาเสียไว้ ใช้ทดสอบเท่านั้น (โมเดลจะไม่เคยเห็นตอน train)\n\n  - รอยขีด: เส้นตรงสีเข้ม\n  - รอยบุบ: จุดกลมสีดำ\n  - รอยร้าว: เส้นหยักจากขอบเข้ามา\n  - ขอบแหว่ง: ขอบฝาหายไปหนึ่งคำ')

def add_defect(img, center, kind):
    img = img.copy(); cx, cy = center
    mask = np.zeros_like(img, dtype=bool)
    a = rng.uniform(0, 2 * np.pi); d = rng.uniform(4, 13)
    px, py = cx + d * np.cos(a), cy + d * np.sin(a)          # ตำแหน่งตำหนิ
    if kind == "scratch":
        t = rng.uniform(0, np.pi)
        dist = np.abs((xx - px) * np.sin(t) - (yy - py) * np.cos(t))
        along = np.abs((xx - px) * np.cos(t) + (yy - py) * np.sin(t))
        mask = (dist < 0.9) & (along < 9); img[mask] -= 0.45
    elif kind == "dent":
        mask = np.hypot(xx - px, yy - py) < 3.0; img[mask] = 0.15
    elif kind == "crack":
        t = a
        for s in np.linspace(10, 24, 30):
            t += rng.normal(0, 0.08)
            mask |= np.hypot(xx - (cx + s * np.cos(t)), yy - (cy + s * np.sin(t))) < 1.0
        img[mask] = 0.2
    elif kind == "chip":
        ex, ey = cx + 25 * np.cos(a), cy + 25 * np.sin(a)
        mask = (np.hypot(xx - ex, yy - ey) < 6.0) & (np.hypot(xx - cx, yy - cy) < 26)
        img[mask] = 0.12
    return np.clip(img, 0, 1).astype(np.float32), mask

DEFECTS = ["scratch", "dent", "crack", "chip"]
TH = {"good": "ฝาดี", "scratch": "รอยขีด", "dent": "รอยบุบ", "crack": "รอยร้าว", "chip": "ขอบแหว่ง"}

fig, axes = plt.subplots(2, 4, figsize=(12, 6.2))
for j, k in enumerate(DEFECTS):
    im, c = make_good_cap()
    bad, m = add_defect(im, c, k)
    axes[0, j].imshow(bad, cmap="gray", vmin=0, vmax=1)
    axes[0, j].set_title(TH[k], color=BAD_C, fontsize=15)
    axes[1, j].imshow(bad, cmap="gray", vmin=0, vmax=1)
    axes[1, j].contour(m, levels=[0.5], colors="red", linewidths=2)   # วงตำแหน่งที่เสีย
    axes[1, j].set_title("ตำแหน่งที่เสีย (เส้นแดง)", fontsize=12)
for a in axes.ravel(): a.axis("off")
plt.tight_layout(); plt.show()

banner('ขั้นที่ 3: เตรียมชุดข้อมูล\n- train: ฝาดี 800 ภาพ ใช้สอนโมเดล (ไม่มีฝาเสียเลย)\n- val: ฝาดี 200 ภาพ ใช้ตั้งเกณฑ์ตัดสิน\n- test: ฝาดี 200 + ฝาเสีย 200 (แบบละ 50) ใช้วัดผล')

train = np.stack([make_good_cap()[0] for _ in range(800)])
val = np.stack([make_good_cap()[0] for _ in range(200)])
test_imgs, test_labels, test_kinds = [], [], []
for _ in range(200):
    test_imgs.append(make_good_cap()[0]); test_labels.append(0); test_kinds.append("good")
for k in DEFECTS:
    for _ in range(50):
        im, c = make_good_cap()
        test_imgs.append(add_defect(im, c, k)[0]); test_labels.append(1); test_kinds.append(k)
test_imgs, test_labels, kinds = np.stack(test_imgs), np.array(test_labels), np.array(test_kinds)

fig, ax = plt.subplots(figsize=(8, 3.2))
names = ["train (ดี)", "val (ดี)", "test ดี", "test เสีย"]
counts = [len(train), len(val), 200, 200]
bars = ax.barh(names, counts, color=[GOOD_C, GOOD_C, GOOD_C, BAD_C])
ax.bar_label(bars, padding=4, fontsize=12); ax.invert_yaxis()
ax.set_title("จำนวนภาพแต่ละชุด: โมเดลเห็นแต่ฝาดีตอน train", fontsize=14)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()

banner('ขั้นที่ 4: สร้างโมเดล Autoencoder\n- Encoder: บีบภาพ 64×64 (4,096 ตัวเลข) ให้เหลือ รหัส 32 ตัวเลข\n- Decoder: เอารหัส 32 ตัวเลขวาดกลับเป็นภาพ 64×64\n\nเพราะรหัสสั้นมาก โมเดลจึงจำได้แค่ *หน้าตาทั่วไปของฝาดี* รายละเอียดแปลกๆ อย่างรอยขีดไม่มีที่เก็บ จึงหายไปตอนวาดกลับ')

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
            nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid() # -> 1x64x64
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

model = AutoEncoder().to(device)
print(f"จำนวนพารามิเตอร์: {sum(p.numel() for p in model.parameters()):,}")

# แผนภาพขนาดข้อมูลในแต่ละชั้น
fig, ax = plt.subplots(figsize=(14, 3.6))
layers = [("ภาพ\n64x64", 64, "#C9D6E8"), ("32x32\nx32", 32, GOOD_C), ("16x16\nx64", 16, GOOD_C),
          ("8x8\nx128", 8, GOOD_C), ("รหัส\n32 ตัว", 4, BAD_C), ("8x8\nx128", 8, GOOD_C),
          ("16x16\nx64", 16, GOOD_C), ("32x32\nx32", 32, GOOD_C), ("ภาพที่\nวาดกลับ", 64, "#C9D6E8")]
x = 0
for i, (lab, size, col) in enumerate(layers):
    h = 0.4 + size / 64 * 2.4
    ax.add_patch(plt.Rectangle((x, -h / 2), 1.0, h, color=col))
    ax.text(x + 0.5, -1.75, lab, ha="center", va="top", fontsize=11)
    if i < len(layers) - 1:
        ax.annotate("", (x + 1.5, 0), (x + 1.05, 0), arrowprops=dict(arrowstyle="->", lw=1.5))
    x += 1.55
ax.text(2.3, 1.75, "Encoder (บีบ)", ha="center", fontsize=13, color=GOOD_C)
ax.text(10.1, 1.75, "Decoder (วาดกลับ)", ha="center", fontsize=13, color=GOOD_C)
ax.set_xlim(-0.2, x); ax.set_ylim(-2.6, 2.1); ax.axis("off")
plt.tight_layout(); plt.show()

banner('ขั้นที่ 5: Train ด้วยฝาดีเท่านั้น\nเป้าหมาย: ภาพที่วาดกลับต้องเหมือนภาพที่ใส่เข้าไปที่สุด (loss = MSE ยิ่งต่ำยิ่งเหมือน)\n\nระหว่าง train จะเก็บภาพที่โมเดลวาดไว้ ให้เห็นว่ามัน ค่อยๆ วาดฝาดีเก่งขึ้น')

X = torch.from_numpy(train).unsqueeze(1).to(device)    # (800, 1, 64, 64)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
probe = X[:3]                                          # ฝา 3 ใบไว้ดูความคืบหน้า
snap_at = sorted({1, 5, EPOCHS})
snaps, losses = {}, []

for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(X), device=device)
    total = 0.0
    for i in range(0, len(X), 64):                     # ทีละ 64 ภาพ
        batch = X[perm[i:i + 64]]
        loss = loss_fn(model(batch), batch)            # วาดกลับแล้วเทียบกับของจริง
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item() * len(batch)
    losses.append(total / len(X))
    if epoch in snap_at:
        model.eval()
        with torch.no_grad():
            snaps[epoch] = model(probe).squeeze(1).cpu().numpy()
    if epoch % 5 == 0 or epoch == 1:
        print(f"epoch {epoch:3d}  loss {losses[-1]:.5f}")

# กราฟ loss + ภาพที่โมเดลวาดในแต่ละช่วง
fig = plt.figure(figsize=(15, 4.6))
ax = fig.add_subplot(1, 2, 1)
ax.plot(range(1, EPOCHS + 1), losses, color=GOOD_C, lw=2.5)
ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("loss (log)")
ax.set_title("loss ลดลง = วาดฝาดีได้เหมือนขึ้น", fontsize=14)
ax.spines[["top", "right"]].set_visible(False)
cols = len(snap_at) + 1
for j in range(cols):
    a = fig.add_subplot(2, 2 * cols, cols + 1 + j)
    img = probe[0, 0].cpu().numpy() if j == 0 else snaps[snap_at[j - 1]][0]
    a.imshow(img, cmap="gray", vmin=0, vmax=1); a.axis("off")
    a.set_title("ภาพจริง" if j == 0 else f"epoch {snap_at[j - 1]}", fontsize=12)
plt.tight_layout(); plt.show()

banner('ขั้นที่ 6: ลองให้โมเดลวาดฝาเสีย\nโมเดลไม่เคยเห็นฝาเสีย มันจึงวาดกลับออกมาเป็น ฝาดี ตำหนิหายไป\n\nheatmap = (ภาพจริง − ภาพที่วาดกลับ)² จุดที่สว่างคือจุดที่ต่างกัน = จุดที่เสีย')

@torch.no_grad()
def score(images):
    model.eval()
    x = torch.from_numpy(images).unsqueeze(1).to(device)
    recon = model(x)
    err = ((x - recon) ** 2).squeeze(1).cpu().numpy()      # heatmap
    flat = err.reshape(len(err), -1)
    k = max(1, int(0.01 * flat.shape[1]))                  # 1% = 40 พิกเซลที่ต่างที่สุด
    s = np.sort(flat, axis=1)[:, -k:].mean(axis=1)         # คะแนนความผิดปกติ
    return s, recon.squeeze(1).cpu().numpy(), err

val_scores, _, _ = score(val)
test_scores, test_recon, test_err = score(test_imgs)

rows = ["good"] + DEFECTS
fig, axes = plt.subplots(len(rows), 3, figsize=(8.4, 2.8 * len(rows)))
for i, k in enumerate(rows):
    idx = np.where(kinds == k)[0][0]
    axes[i, 0].imshow(test_imgs[idx], cmap="gray", vmin=0, vmax=1)
    axes[i, 1].imshow(test_recon[idx], cmap="gray", vmin=0, vmax=1)
    axes[i, 2].imshow(test_imgs[idx], cmap="gray", vmin=0, vmax=1)
    axes[i, 2].imshow(test_err[idx], cmap="hot", alpha=0.65, vmin=0, vmax=0.4)
    axes[i, 0].set_ylabel(TH[k], fontsize=15, color=GOOD_C if k == "good" else BAD_C)
    axes[i, 2].set_xlabel(f"คะแนน {test_scores[idx]:.3f}", fontsize=12)
    for a in axes[i]: a.set_xticks([]); a.set_yticks([])
for j, t in enumerate(["1) ภาพจริง", "2) โมเดลวาดกลับ", "3) จุดที่ต่าง"]):
    axes[0, j].set_title(t, fontsize=14)
plt.tight_layout(); plt.show()

banner('ขั้นที่ 7: ให้คะแนนและตั้งเกณฑ์\n- คะแนน = ค่าเฉลี่ยของ 1% พิกเซลที่ต่างมากที่สุด\n  (ไม่ใช้ค่าเฉลี่ยทั้งภาพ เพราะรอยเสียเล็กนิดเดียว จะถูกกลบจนมองไม่เห็น)\n- เกณฑ์ = คะแนนที่ฝาดี 99% ไม่เกิน (ดูจากชุด val) ถ้าคะแนนสูงกว่าเกณฑ์ = เสีย')

threshold = float(np.percentile(val_scores, 99))
pred = (test_scores > threshold).astype(int)
auroc = roc_auc_score(test_labels, test_scores)

fig, ax = plt.subplots(figsize=(10, 4.6))
bins = np.linspace(0, test_scores.max() * 1.05, 50)
ax.hist(test_scores[test_labels == 0], bins, color=GOOD_C, alpha=0.85, label="ฝาดี")
ax.hist(test_scores[test_labels == 1], bins, color=BAD_C, alpha=0.85, label="ฝาเสีย")
ax.axvline(threshold, color=INK, ls="--", lw=2)
ax.text(threshold, ax.get_ylim()[1] * 0.9, "  เกณฑ์ตัดสิน", fontsize=13)
ax.set_xlabel("คะแนนความผิดปกติ (ยิ่งมาก ยิ่งแปลก)", fontsize=12); ax.set_ylabel("จำนวนภาพ")
ax.set_title(f"คะแนนฝาดีกับฝาเสียแยกกันชัด  AUROC = {auroc:.3f}", fontsize=15)
ax.legend(fontsize=13); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
print(f"เกณฑ์ = {threshold:.4f} · AUROC = {auroc:.3f} (1.0 = แยกได้สมบูรณ์, 0.5 = เดาสุ่ม)")

banner('ขั้นที่ 8: วัดผล\nตารางทายถูก/ผิด และเปอร์เซ็นต์ที่ตรวจเจอฝาเสียแต่ละแบบ')

cm = confusion_matrix(test_labels, pred)
rates = [(pred[kinds == k] == 1).mean() * 100 for k in DEFECTS]
false_alarm = (pred[kinds == "good"] == 1).mean() * 100

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.3]})
a1.imshow(cm, cmap="Blues")
for (r, c), v in np.ndenumerate(cm):
    a1.text(c, r, str(v), ha="center", va="center", fontsize=24,
            color="white" if v > cm.max() / 2 else INK)
a1.set_xticks([0, 1], ["ทายว่าดี", "ทายว่าเสีย"], fontsize=12)
a1.set_yticks([0, 1], ["ของจริง: ดี", "ของจริง: เสีย"], fontsize=12)
a1.set_title("ตารางทายถูก/ผิด", fontsize=14)
bars = a2.bar([TH[k] for k in DEFECTS], rates, color=BAD_C)
a2.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=13)
a2.set_ylim(0, 115); a2.set_ylabel("% ที่ตรวจเจอ")
a2.set_title(f"ตรวจเจอฝาเสียแต่ละแบบ · ฝาดีถูกแจ้งผิด {false_alarm:.1f}%", fontsize=14)
a2.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()

banner('ขั้นที่ 9: ลองตรวจฝาใบใหม่ (โชว์สดได้)\nสุ่มฝาใบใหม่ที่โมเดลไม่เคยเห็น แล้วให้โมเดลตัดสินว่าดีหรือเสีย\nเปลี่ยน kind เป็น "good", "scratch", "dent", "crack", "chip" หรือ None (สุ่ม) แล้วรันเซลล์นี้ซ้ำได้เรื่อยๆ')

def inspect(kind=None):
    kind = kind or rng.choice(["good"] + DEFECTS)
    im, c = make_good_cap()
    if kind != "good":
        im, _ = add_defect(im, c, kind)
    s, recon, err = score(im[None])
    bad = s[0] > threshold
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    axes[0].imshow(im, cmap="gray", vmin=0, vmax=1); axes[0].set_title(f"ของจริง: {TH[kind]}", fontsize=13)
    axes[1].imshow(recon[0], cmap="gray", vmin=0, vmax=1); axes[1].set_title("โมเดลวาดกลับ", fontsize=13)
    axes[2].imshow(im, cmap="gray", vmin=0, vmax=1)
    axes[2].imshow(err[0], cmap="hot", alpha=0.65, vmin=0, vmax=0.4); axes[2].set_title("จุดที่ต่าง", fontsize=13)
    for a in axes: a.axis("off")
    verdict = "เสีย" if bad else "ดี"
    fig.suptitle(f"โมเดลตัดสิน: {verdict}  (คะแนน {s[0]:.3f} · เกณฑ์ {threshold:.3f})",
                 fontsize=15, color=BAD_C if bad else GOOD_C)
    plt.tight_layout(); plt.show()

inspect("scratch")
inspect("good")

banner('สรุป\n1. Train ด้วยของดีอย่างเดียว: ไม่ต้องมีตัวอย่างของเสีย เหมาะกับโรงงานที่ของเสียหายาก\n2. โมเดลวาดได้แค่ของดี: ตำหนิจึงหายไปในภาพที่วาดกลับ\n3. ภาพจริง − ภาพที่วาดกลับ = heatmap: ได้ทั้ง *คะแนน* (ดี/เสีย) และ *ตำแหน่ง* ที่เสีย\n\n ข้อจำกัด\n- ข้อมูลนี้จำลองขึ้น จึงง่ายกว่าของจริงมาก ผลจริงจะไม่สมบูรณ์ขนาดนี้\n- ถ้าของดีเองหน้าตาแปรผันมาก (หมุน, แสงเปลี่ยนแรง) โมเดลจะแยกไม่ออก\n- ตำหนิที่จางมากหรือคล้ายลวดลายปกติอาจตรวจไม่เจอ\n\nงานจริงที่เก่งกว่านี้ เช่น AnomalyDiffusion (AAAI 2024) ใช้ diffusion model สร้างภาพของเสียเพิ่มมาช่วย train')
