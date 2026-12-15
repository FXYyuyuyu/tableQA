# -*- coding: utf-8 -*-
"""开题报告第 3 章插图生成器（diagram-design 规范 + 学位论文单色风格）。

设计皮肤（本项目自定义，非 skill 默认橙色编辑风）：
    paper #ffffff / ink #1a1a1a / muted #5a5a5a / soft #8a8a8a
    store #f2f2f2 / zone 虚线 rgba(0,0,0,.28) / accent #1f4e79（每图≤2处）
字体：中文 Noto Sans CJK SC；数学符号 Times New Roman 斜体（$...$，_ 后一字符为下标）。
几何：4px 栅格；连接线一律正交 + r=8 圆角；标签带不透明遮罩且与线留 8px；
      连线先于方框绘制；分区（zone）先于连线绘制。
输出：每图一个自包含 .html（含 role/title/desc）+ 供截图用的 .render.html。
"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))

PAPER = "#ffffff"
INK = "#1a1a1a"
MUTED = "#5a5a5a"
SOFT = "#8a8a8a"
STORE = "#f2f2f2"
TINT = "#f7f7f7"
ZONE = "rgba(0,0,0,0.30)"
RULE = "rgba(0,0,0,0.22)"
ACCENT = "#1f4e79"
ACCENT_TINT = "#eef3f8"
CJK = "'Noto Sans CJK SC','Source Han Sans SC',sans-serif"
MATH = "'Times New Roman','Noto Serif CJK SC',serif"


# ---------------------------------------------------------------- 文本
def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def tspans(text, size):
    """$...$ 内为 Times 斜体数学；数学段中 _x 表示下标。"""
    out = []
    for i, part in enumerate(re.split(r"\$", text)):
        if i % 2 == 0:
            if part:
                out.append(esc(part))
            continue
        j = 0
        while j < len(part):
            if part[j] == "_" and j + 1 < len(part):
                k = j + 1
                sub = part[k]
                if sub == "{":
                    e = part.index("}", k)
                    sub = part[k + 1:e]
                    j = e + 1
                else:
                    j = k + 1
                out.append('<tspan font-family="%s" font-style="italic" font-size="%.1f" '
                           'dy="%.1f">%s</tspan><tspan dy="%.1f">​</tspan>'
                           % (MATH, size * 0.72, size * 0.22, esc(sub), -size * 0.22))
            else:
                m = re.match(r"[^_]+", part[j:])
                out.append('<tspan font-family="%s" font-style="italic">%s</tspan>'
                           % (MATH, esc(m.group(0))))
                j += m.end()
    return "".join(out)


def text(x, y, s, size=14, fill=INK, weight="400", anchor="middle"):
    return ('<text x="%d" y="%d" fill="%s" font-size="%d" font-weight="%s" '
            'font-family=%s text-anchor="%s">%s</text>'
            % (x, y, fill, size, weight, '"%s"' % CJK, anchor, tspans(s, size)))


def masked_text(x, y, s, size=13, fill=MUTED, anchor="middle", pad=6):
    w = int(sum(2.0 if ord(c) > 0x2000 else 1.0 for c in re.sub(r"[$_{}]", "", s)) * size * 0.52) + pad * 2
    mx = {"middle": x - w // 2, "start": x - pad, "end": x - w + pad}[anchor]
    return ('<rect x="%d" y="%d" width="%d" height="%d" fill="%s"/>%s'
            % (mx, y - size, w, size + 6, PAPER, text(x, y, s, size, fill, "400", anchor)))


# ---------------------------------------------------------------- 图元
def box(x, y, w, h, lines, fill=PAPER, stroke=INK, sw=1.1, r=6, align="middle", pad=18):
    """lines: [(文本, 字号, 颜色, 粗细)]，整体垂直居中；align=start 时左对齐。"""
    cx, cy = x + w // 2, y + h // 2
    tx = cx if align == "middle" else x + pad
    parts = ['<rect x="%d" y="%d" width="%d" height="%d" rx="%d" fill="%s"/>' % (x, y, w, h, r, PAPER),
             '<rect x="%d" y="%d" width="%d" height="%d" rx="%d" fill="%s" stroke="%s" stroke-width="%.1f"/>'
             % (x, y, w, h, r, fill, stroke, sw)]
    lh = [ln[1] + 7 for ln in lines]
    total = sum(lh)
    top = cy - total / 2.0
    acc = top
    for (s, size, color, weight), h_ in zip(lines, lh):
        acc += h_
        parts.append(text(tx, int(round(acc - 7 - size * 0.18)), s, size, color, weight, align))
    return "".join(parts)


def store(x, y, w, h, lines):
    return box(x, y, w, h, lines, fill=STORE, stroke=MUTED, sw=1.0)


def zone(x, y, w, h, label):
    return ('<rect x="%d" y="%d" width="%d" height="%d" rx="8" fill="none" stroke="%s" '
            'stroke-width="1" stroke-dasharray="5,4"/>%s'
            % (x, y, w, h, ZONE, masked_text(x + 20, y + 21, label, 14, MUTED, "start")))


def vline(x, y1, y2, dashed=False, color=MUTED, head=True):
    return ('<path d="M %d,%d V %d" fill="none" stroke="%s" stroke-width="1.2"%s%s/>'
            % (x, y1, y2, color, ' stroke-dasharray="4,3"' if dashed else '',
               ' marker-end="url(#ar)"' if head else ''))


def hline(y, x1, x2, dashed=False, color=MUTED, head=True):
    return ('<path d="M %d,%d H %d" fill="none" stroke="%s" stroke-width="1.2"%s%s/>'
            % (x1, y, x2, color, ' stroke-dasharray="4,3"' if dashed else '',
               ' marker-end="url(#ar)"' if head else ''))


def path(d, dashed=False, color=MUTED, head=True):
    return ('<path d="%s" fill="none" stroke="%s" stroke-width="1.2"%s%s/>'
            % (d, color, ' stroke-dasharray="4,3"' if dashed else '',
               ' marker-end="url(#ar)"' if head else ''))


# ---------------------------------------------------------------- 文件
HTML = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8">
<title>%(title)s</title>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
body{background:#fff;color:#1a1a1a;font-family:%(cjk)s;padding:2rem;
     display:flex;align-items:center;justify-content:center}
.frame{max-width:1100px;width:100%%}
h1{font-size:1.05rem;font-weight:600;margin-bottom:1rem;color:#1a1a1a}
svg{width:100%%;display:block}
</style></head><body><div class="frame">
<h1>%(title)s</h1>
%(svg)s
</div></body></html>"""

RENDER = """<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
*{margin:0;padding:0}html,body{background:#fff}svg{display:block;width:%(w)dpx;height:%(h)dpx}
</style></head><body>%(svg)s</body></html>"""


def svg(slug, w, h, title, desc, body):
    return ('<svg viewBox="0 0 %d %d" xmlns="http://www.w3.org/2000/svg" role="img" '
            'aria-labelledby="%s-title %s-desc">'
            '<title id="%s-title">%s</title><desc id="%s-desc">%s</desc>'
            '<defs><marker id="ar" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">'
            '<polygon points="0 0, 8 3, 0 6" fill="%s"/></marker>'
            '<marker id="ar-a" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">'
            '<polygon points="0 0, 8 3, 0 6" fill="%s"/></marker></defs>'
            '<rect width="100%%" height="100%%" fill="%s"/>%s</svg>'
            % (w, h, slug, slug, slug, esc(title), slug, esc(desc), MUTED, ACCENT, PAPER, body))


def write(slug, w, h, title, desc, body):
    s = svg(slug, w, h, title, desc, body)
    open(os.path.join(HERE, slug + ".html"), "w").write(
        HTML % {"title": title, "svg": s, "cjk": CJK})
    open(os.path.join(HERE, slug + ".render.html"), "w").write(
        RENDER % {"svg": s, "w": w, "h": h})
    print("wrote", slug + ".html", "(%dx%d)" % (w, h))
