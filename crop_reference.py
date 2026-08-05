from PIL import Image
import os

SOURCE_IMAGE = 'Isyarat_Bisindo.jpg'
OUTPUT_DIR = 'reference_images'

os.makedirs(OUTPUT_DIR, exist_ok=True)

img = Image.open(SOURCE_IMAGE)

# koordinat presisi hasil deteksi otomatis batas sel (bukan pembagian rata)
row_bounds = [(30, 107), (111, 187), (191, 267), (271, 347), (351, 428)]
col_bounds = [(19, 111), (121, 212), (222, 313), (324, 415), (426, 516), (527, 618)]

grid = [
    ['A', None, None, None, None, 'B'],
    ['C', 'D', 'E', 'F', 'G', 'H'],
    ['I', 'J', 'K', 'L', 'M', 'N'],
    ['O', 'P', 'Q', 'R', 'S', 'T'],
    ['U', 'V', 'W', 'X', 'Y', 'Z'],
]

for r, (top, bottom) in enumerate(row_bounds):
    for c, (left, right) in enumerate(col_bounds):
        letter = grid[r][c]
        if letter is None:
            continue
        crop = img.crop((left, top, right, bottom))
        crop.save(f'{OUTPUT_DIR}/{letter}.png')

print("Selesai crop 26 huruf.")