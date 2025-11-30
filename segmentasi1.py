import cv2
import numpy as np
import os

# Membuat folder hasil segmentasi
os.makedirs("segmentasi_output", exist_ok=True)

# Metode Dasar Deteksi Tepi 

# Metode Roberts 
def roberts(img):
    gx = np.array([[1, 0],
                   [0, -1]])
    gy = np.array([[0, 1],
                   [-1, 0]])
    g1 = cv2.filter2D(img, -1, gx)
    g2 = cv2.filter2D(img, -1, gy)
    return cv2.normalize(np.abs(g1) + np.abs(g2), None, 0, 255, cv2.NORM_MINMAX)

# Metode Prewitt
def prewitt(img):
    kx = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]])

    ky = np.array([[-1, -1, -1],
                   [0,   0,  0],
                   [1,   1,  1]])

    gx = cv2.filter2D(img, -1, kx)
    gy = cv2.filter2D(img, -1, ky)
    return cv2.normalize(np.abs(gx) + np.abs(gy), None, 0, 255, cv2.NORM_MINMAX)

# Metode Sobel
def sobel(img):
    gx = cv2.Sobel(img, -1, 1, 0, ksize=3)
    gy = cv2.Sobel(img, -1, 0, 1, ksize=3)
    return cv2.normalize(np.abs(gx) + np.abs(gy), None, 0, 255, cv2.NORM_MINMAX)

# Metode Frei-Chen
def frei_chen(img):
    a = 1 / np.sqrt(2)

    kx = np.array([[-1, 0, 1],
                   [-a, 0, a],
                   [-1, 0, 1]])

    ky = np.array([[-1, -a, -1],
                   [0,   0,  0],
                   [1,   a,  1]])

    gx = cv2.filter2D(img, -1, kx)
    gy = cv2.filter2D(img, -1, ky)
    return cv2.normalize(np.abs(gx) + np.abs(gy), None, 0, 255, cv2.NORM_MINMAX)


# Citra yang diproses (Total 4 Citra Grayscale Portrait dan Landscape) 
citra_list = {
    "potrait_gray_sp01": "output_fix/potrait_gray_sp01.jpg",
    "potrait_gray_gs30": "output_fix/potrait_gray_gs30.jpg",
    "land_gray_sp01":    "output_fix/land_gray_sp01.jpg",
    "land_gray_gs30":    "output_fix/land_gray_gs30.jpg",
}

# 4 Metode yang dipakai 
ops = {
    "roberts": roberts,
    "prewitt": prewitt,
    "sobel": sobel,
    "frei_chen": frei_chen
}

print("\nMEMULAI PROSES SEGMENTASI\n")

# Perulangan untuk 4 citra × 4 metode = 16 output citra
for nama, path in citra_list.items():

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Tidak ditemukan:", path)
        continue

    for opname, func in ops.items():
        hasil = func(img)
        outname = f"{nama}_{opname}.jpg"
        cv2.imwrite("segmentasi_output/" + outname, hasil)
        print(outname, "tersimpan")

print("\nPROSES SEGMENTASI SELESAI")