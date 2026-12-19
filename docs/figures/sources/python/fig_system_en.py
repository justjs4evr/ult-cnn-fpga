"""그림 2. 두 카메라와 연산 장치의 역할 분담 (원본 im-001 재작도)"""
from common import *

W, H = 84, 50
fig, ax = canvas(W, H)
FS = 7
MONO = "DejaVu Sans Mono"
EC, FC, TC = GRAY, "#F3F4F6", NAVY

cols = [(0.8, 23.6), (29.3, 23.6), (56.8, 23.6)]   # (x, w)
rows = [2.0, 20.0, 38.0]
BH = 9.6


def node(c, r, s, ec=EC, fc=FC):
    x, w = cols[c]
    y = rows[r]
    box(ax, x, y, w, BH, ec=ec, fc=fc, lw=0.8, r=1.0)
    txt(ax, x + w / 2, y + BH / 2, s, FS, "normal", TC, ls=1.3)
    return x, y, w


def cy(r):
    return rows[r] + BH / 2


node(0, 0, "Object camera A\nPi CSI input")
node(2, 0, "Raspberry Pi 3B+\nYOLO + control", BLUE, F_BLUE)
node(0, 1, "Lane camera B\nOV3660")
node(1, 1, "XIAO ESP32S3\npreprocessing", TEAL, F_TEAL)
node(2, 1, "Tang Nano 20K\nCNN inference", ORANGE, F_ORANGE)
node(1, 2, "4-wheel vehicle\n(actuation)")
node(2, 2, "UNO + PCA9685\nmotor PWM")

AC = NAVY
lw = 0.9
# 카메라 A → Pi
arrow(ax, [(cols[0][0] + cols[0][1], cy(0)), (cols[2][0], cy(0))], AC, lw, hs=1.5)
txt(ax, 41.0, cy(0) - 2.0, "frames for object detection", 7, "normal", TC)
# 카메라 B → XIAO → Tang
arrow(ax, [(cols[0][0] + cols[0][1], cy(1)), (cols[1][0], cy(1))], AC, lw, hs=1.5)
arrow(ax, [(cols[1][0] + cols[1][1], cy(1)), (cols[2][0], cy(1))], AC, lw, hs=1.5)
txt(ax, 41.0, rows[1] + BH + 3.0, "4,352-byte payload / UART 460800", 7, "normal", TC)
# Tang → Pi (36-byte)
tx = cols[2][0] + cols[2][1] / 2
arrow(ax, [(tx, rows[1]), (tx, rows[0] + BH)], AC, lw, hs=1.5)
txt(ax, tx - 1.2, (rows[0] + BH + rows[1]) / 2, "36-byte", 7, "normal", TC, ha="right")
# Pi → UNO (USB)
rx = 81.6
pr = cols[2][0] + cols[2][1]
arrow(ax, [(pr, cy(0)), (rx, cy(0)), (rx, cy(2)), (pr, cy(2))], AC, lw, hs=1.5)
txt(ax, rx + 1.0, (cy(0) + cy(2)) / 2, "USB", 7, "normal", TC, rotation=90)
# UNO → 차량
arrow(ax, [(cols[2][0], cy(2)), (cols[1][0] + cols[1][1], cy(2))], AC, lw, hs=1.5)

save(fig, "fig_system_en")
