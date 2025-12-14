import cv2
import numpy as np
import os

# Output
os.makedirs("segmentasi_output", exist_ok=True)

# Metode Roberts
def roberts(citra_asli):
    gx = np.array([[1, 0],
                   [0, -1]])
    gy = np.array([[0, 1],
                   [-1, 0]])
    g1 = cv2.filter2D(citra_asli, -1, gx)
    g2 = cv2.filter2D(citra_asli, -1, gy)
    return cv2.normalize(np.abs(g1) + np.abs(g2), None, 0, 255, cv2.NORM_MINMAX)

# Metode Prewitt
def prewitt(citra_asli):
    kx = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]])
    ky = np.array([[-1, -1, -1],
                   [0,  0,  0],
                   [1,  1,  1]])
    gx = cv2.filter2D(citra_asli, -1, kx)
    gy = cv2.filter2D(citra_asli, -1, ky)
    return cv2.normalize(np.abs(gx) + np.abs(gy), None, 0, 255, cv2.NORM_MINMAX)

# Metode Sobel
def sobel(citra_asli):
    gx = cv2.Sobel(citra_asli, -1, 1, 0, ksize=3)
    gy = cv2.Sobel(citra_asli, -1, 0, 1, ksize=3)
    return cv2.normalize(np.abs(gx) + np.abs(gy), None, 0, 255, cv2.NORM_MINMAX)

# Metode Frei_Chen
def frei_chen(citra_asli):
    a = 1 / np.sqrt(2)
    kx = np.array([[-1, 0, 1],
                   [-a, 0, a],
                   [-1, 0, 1]])
    ky = np.array([[-1, -a, -1],
                   [0,   0,  0],
                   [1,   a,  1]])
    gx = cv2.filter2D(citra_asli, -1, kx)
    gy = cv2.filter2D(citra_asli, -1, ky)
    return cv2.normalize(np.abs(gx) + np.abs(gy), None, 0, 255, cv2.NORM_MINMAX)

# Filter
def mean_filter(citra_asli):
    return cv2.blur(citra_asli, (3, 3))

def median_filter(citra_asli):
    return cv2.medianBlur(citra_asli, 3)

def max_filter(citra_asli):
    return cv2.dilate(citra_asli, np.ones((3, 3), np.uint8))

def min_filter(citra_asli):
    return cv2.erode(citra_asli, np.ones((3, 3), np.uint8))

# Noise
def salt_pepper(citra_asli, amount=0.1):
    citra_bernoise = citra_asli.copy()
    num = int(amount * citra_asli.size)

    coords = [np.random.randint(0, i - 1, num) for i in citra_asli.shape]
    citra_bernoise[coords[0], coords[1]] = 255

    coords = [np.random.randint(0, i - 1, num) for i in citra_asli.shape]
    citra_bernoise[coords[0], coords[1]] = 0

    return citra_bernoise

def gaussian_noise(citra_asli, mean=0, sigma=30):
    gauss = np.random.normal(mean, sigma, citra_asli.shape)
    citra_bernoise = citra_asli.astype("float") + gauss
    return np.clip(citra_bernoise, 0, 255).astype("uint8")

# MSE
def mse(img1, img2):
    return np.mean((img1.astype("float") - img2.astype("float")) ** 2)

# DATA INPUT
daftar_citra = {
    "land_gray": "output_fix/land_gray.jpg",
    "potrait_gray": "output_fix/potrait_gray.jpg"
}

operator_tepi = {
    "roberts": roberts,
    "prewitt": prewitt,
    "sobel": sobel,
    "frei_chen": frei_chen
}

filter_noise = {
    "mean": mean_filter,
    "median": median_filter,
    "max": max_filter,
    "min": min_filter
}

jenis_noise = {
    "sp": salt_pepper,
    "gaussian": gaussian_noise
}

print("\n PROSES SEGMENTASI & MSE \n")

# PROSES UTAMA
for nama, path in daftar_citra.items():
    citra_asli = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if citra_asli is None:
        print("File tidak ditemukan:", path)
        continue

    print(f"\n>>> CITRA: {nama}")

    # 1 Tanpa Noise
    for nama_operator, ofunc in operator_tepi.items():
        hasil = ofunc(citra_asli)
        nama_file = f"{nama}_ori_{nama_operator}.jpg"
        cv2.imwrite("segmentasi_output/" + nama_file, hasil)
        print(nama_file, "| MSE:", mse(citra_asli, hasil))

    # 2 Menggunakan Noise
    for nama_noise, fungsi_noise in jenis_noise.items():
        citra_bernoise = fungsi_noise(citra_asli)

        for nama_operator, ofunc in operator_tepi.items():
            hasil = ofunc(citra_bernoise)
            nama_file = f"{nama}_{nama_noise}_{nama_operator}.jpg"
            cv2.imwrite("segmentasi_output/" + nama_file, hasil)
            print(nama_file, "| MSE:", mse(citra_asli, hasil))

        # 3 Noise + Filter
        for nama_filter, fungsi_filter in filter_noise.items():
            citra_filter = fungsi_filter(citra_bernoise)

            for nama_operator, ofunc in operator_tepi.items():
                hasil = ofunc(citra_filter)
                nama_file = f"{nama}_{nama_noise}_{nama_filter}_{nama_operator}.jpg"
                cv2.imwrite("segmentasi_output/" + nama_file, hasil)
                print(nama_file, "| MSE:", mse(citra_asli, hasil))

print("\n PROSES SELESAI | TOTAL 88 OUTPUT + 88 NILAI MSE ")