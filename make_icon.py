from PIL import Image, ImageDraw, ImageFilter

SS = 2048  # render 2x lebih besar, lalu diperkecil supaya halus
K = SS / 1024

# 21 titik landmark tangan terbuka (koordinat kanvas 1024)
P = [
    (512, 800),                                   # 0 pergelangan
    (400, 720), (320, 620), (270, 520), (240, 430),   # jempol
    (420, 520), (395, 390), (380, 300), (368, 220),   # telunjuk
    (500, 500), (500, 360), (500, 265), (500, 180),   # tengah
    (580, 520), (605, 395), (620, 310), (632, 235),   # manis
    (650, 570), (695, 470), (722, 400), (745, 335),   # kelingking
]
CONN = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
TIPS = {4, 8, 12, 16, 20}

ACCENT = (124, 159, 255)
TIP_COLOR = (74, 222, 128)
WHITE = (240, 244, 255)


def pt(i):
    x, y = P[i]
    return (x * K, y * K)


# latar gradien vertikal
bg = Image.new('RGBA', (SS, SS))
bd = ImageDraw.Draw(bg)
top, bot = (52, 56, 96), (20, 20, 34)
for y in range(SS):
    t = y / (SS - 1)
    c = tuple(int(top[j] + (bot[j] - top[j]) * t) for j in range(3)) + (255,)
    bd.line((0, y, SS, y), fill=c)

# lapisan glow
glow = Image.new('RGBA', (SS, SS), (0, 0, 0, 0))
gd = ImageDraw.Draw(glow)
for a, b in CONN:
    gd.line((pt(a), pt(b)), fill=ACCENT + (255,), width=int(46 * K))
for i in range(21):
    x, y = pt(i)
    r = (46 if i in TIPS else 34) * K
    gd.ellipse((x - r, y - r, x + r, y + r), fill=(TIP_COLOR if i in TIPS else ACCENT) + (255,))
glow = glow.filter(ImageFilter.GaussianBlur(34 * K))
bg = Image.alpha_composite(bg, glow)

# kerangka tangan
fg = Image.new('RGBA', (SS, SS), (0, 0, 0, 0))
fd = ImageDraw.Draw(fg)
for a, b in CONN:
    fd.line((pt(a), pt(b)), fill=WHITE + (255,), width=int(24 * K))
for a, b in CONN:
    for i in (a, b):
        x, y = pt(i)
        r = 12 * K
        fd.ellipse((x - r, y - r, x + r, y + r), fill=WHITE + (255,))
for i in range(21):
    x, y = pt(i)
    if i in TIPS:
        r = 40 * K
        fd.ellipse((x - r, y - r, x + r, y + r), fill=TIP_COLOR + (255,), outline=WHITE + (255,), width=int(8 * K))
    else:
        r = 26 * K
        fd.ellipse((x - r, y - r, x + r, y + r), fill=ACCENT + (255,), outline=WHITE + (255,), width=int(7 * K))
bg = Image.alpha_composite(bg, fg)

# bentuk persegi membulat + garis tepi tipis
mask = Image.new('L', (SS, SS), 0)
md = ImageDraw.Draw(mask)
md.rounded_rectangle((0, 0, SS - 1, SS - 1), radius=int(230 * K), fill=255)
out = Image.new('RGBA', (SS, SS), (0, 0, 0, 0))
out.paste(bg, (0, 0), mask)
od = ImageDraw.Draw(out)
od.rounded_rectangle((int(6 * K), int(6 * K), SS - int(6 * K), SS - int(6 * K)),
                     radius=int(224 * K), outline=ACCENT + (255,), width=int(12 * K))

final = out.resize((1024, 1024), Image.LANCZOS)
final.save('bisindo_icon.png')
final.save('bisindo.ico', sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
print('bisindo.ico dan bisindo_icon.png dibuat')
