"""그림 7. 보관 평가 데이터(2,406장) 혼동행렬 (원본 im-008 재작도)"""
from common import *

cls = ["straight", "left", "right", "sharp L", "sharp R", "stop"]
M = np.array([
    [92, 2, 6, 0, 0, 13],
    [4, 85, 4, 2, 0, 10],
    [6, 11, 145, 0, 1, 14],
    [7, 13, 2, 533, 71, 12],
    [20, 1, 54, 82, 1145, 12],
    [1, 2, 0, 1, 0, 55],
])
assert M.sum() == 2406 and np.trace(M) == 2055
R = M / M.sum(axis=1, keepdims=True)          # 행 정규화 (재현율)

W, H = 75, 70
fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0.20, 0.075, 0.785, 0.835])
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("oi_blue", ["#F4F8FB", "#56B4E9", "#0072B2", "#0B3C5D"])
for i in range(6):          # 벡터 사각형으로 셀을 그림 (래스터 보간 방지)
    for j in range(6):
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=cmap(0.02 + 0.95 * R[i, j]),
                               ec="white", lw=1.0, zorder=1))
ax.set_xlim(-0.5, 5.5)
ax.set_ylim(5.5, -0.5)
ax.set_aspect("equal")
for i in range(6):
    for j in range(6):
        v = R[i, j]
        ax.text(j, i, f"{M[i, j]:,}", ha="center", va="center", fontsize=7,
                color="white" if v > 0.45 else NAVY,
                fontweight="bold" if i == j else "normal")
ax.set_xticks(range(6))
ax.set_yticks(range(6))
ax.set_xticklabels(cls, fontsize=7)
ax.set_yticklabels(cls, fontsize=7)
ax.xaxis.set_ticks_position("bottom")
ax.xaxis.set_label_position("top")
ax.set_xlabel("Predicted class", fontsize=7.5, fontweight="bold", color=NAVY, labelpad=4)
ax.set_ylabel("True class", fontsize=7.5, fontweight="bold", color=NAVY, labelpad=4)
ax.tick_params(length=0, pad=2, colors=NAVY)
for sp in ax.spines.values():
    sp.set_visible(False)
save(fig, "fig_confusion_en")
