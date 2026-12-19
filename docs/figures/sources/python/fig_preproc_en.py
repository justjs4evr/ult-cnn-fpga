"""그림 4. 전처리 과정 (원본 im-003 재작도)

세 영상은 원본 그림(im-003)에서 잘라 원래 해상도(160×120, 16×16, 64×64)로
되돌린 뒤 nearest-neighbor로 확대해 넣었다. 16×16은 원본에서 화살표가 영상 위를
지나가므로 각 칸의 중앙값(median)으로 복원했다. 라벨과 화살표는 벡터.
"""
import numpy as np
from PIL import Image
from matplotlib.patches import FancyArrowPatch
from common import *

SRC = "/home/claude/work/orig_pages/im-003.png"
g = Image.open(SRC).convert("L")
a = np.array(g).astype(float)

# Raw 160×120 (원본 그림에서 x 0–383, y 26–313 영역)
orig = np.array(g.crop((0, 26, 383, 313)).resize((160, 120), Image.BOX))
# Steering 16×16: 칸 중앙값으로 복원 (x 573–746, y 36–209)
x0, y0, x1, y1 = 573, 36, 746, 209
cw, ch = (x1 - x0) / 16, (y1 - y0) / 16
s16 = np.zeros((16, 16))
for i in range(16):
    for j in range(16):
        ya, yb = int(round(y0 + i * ch + 2)), int(round(y0 + (i + 1) * ch - 2))
        xa, xb = int(round(x0 + j * cw + 2)), int(round(x0 + (j + 1) * cw - 2))
        s16[i, j] = np.median(a[ya:yb, xa:xb])
# Context 64×64 (x 866–1039, y 36–209)
c64 = np.array(g.crop((866, 36, 1039, 209)).resize((64, 64), Image.BOX))


def up(img, k):
    return np.kron(img, np.ones((k, k)))


W, H = 84, 33
fig, ax = canvas(W, H)
FS = 7

# 위치(mm)
OX, OY, OW = 0.6, 2.0, 30.0
OH = OW * 120 / 160
SX, SY, SS = 41.0, 7, 15.0
CX, CY, CS = 66.0, 7, 15.0

ax.imshow(up(orig, 4), cmap="gray", vmin=0, vmax=255, interpolation="none",
          extent=(OX, OX + OW, OY + OH, OY), zorder=2)
ax.imshow(up(s16, 16), cmap="gray", vmin=0, vmax=255, interpolation="none",
          extent=(SX, SX + SS, SY + SS, SY), zorder=2)
ax.imshow(up(c64, 4), cmap="gray", vmin=0, vmax=255, interpolation="none",
          extent=(CX, CX + CS, CY + CS, CY), zorder=2)
for (x, y, w, h) in [(OX, OY, OW, OH), (SX, SY, SS, SS), (CX, CY, CS, CS)]:
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#9AA4AD", lw=0.4, zorder=3))

# 화살표: 원본 → 조향, 원본 → 문맥(조향 영상 위로 돌아감)
start = (OX + OW + 1.2, SY + SS / 2)
arrow(ax, [start, (SX - 0.6, SY + SS / 2)], NAVY, lw=0.8, hs=1.5)
fa = FancyArrowPatch((OX + OW + 1.2, SY + 3.0), (CX - 0.6, CY + 3.0),
                     connectionstyle="arc3,rad=-0.38", arrowstyle="-|>",
                     mutation_scale=6.5, lw=0.8, color=NAVY, zorder=4,
                     shrinkA=0, shrinkB=0)
ax.add_patch(fa)

txt(ax, OX + OW / 2, OY + OH + 3.0, "Raw 160×120", FS, "normal", NAVY)
txt(ax, SX + SS / 2, SY + SS + 3.0, "Steering 16×16", FS, "normal", NAVY)
txt(ax, CX + CS / 2, CY + CS + 3.0, "Context 64×64", FS, "normal", NAVY)
txt(ax, (SX + CX + CS) / 2, SY + SS + 7.6, "256 bytes + 4,096 bytes", 7, "normal",
    NAVY)

save(fig, "fig_preproc_en")
