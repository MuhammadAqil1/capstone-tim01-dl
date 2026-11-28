"""Buat data IMU sintetis untuk pengujian lokal Sprint 1.

Data ini TIDAK mencerminkan rekaman nyata — hanya untuk memastikan
pipeline data.py dapat berjalan tanpa data asli dari DSWorkbench.
Data asli harus diunduh dari DSWorkbench sebelum evaluasi final.
"""
import numpy as np
from pathlib import Path

SESI = "sesi-20261116-142449"
PARTISIPAN = ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]
AKTIVITAS = [
    "duduk diam",
    "mengetik",
    "menulis",
    "berdiri",
    "berjalan melintas",
    "mengambil barang dari kotak",
]

out = Path("data") / SESI
out.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(2026)

# --- Buat label.csv ---
kondisi = []
no = 1
t_host = 1700000000.0  # Unix timestamp awal (Nov 2026)
for p in PARTISIPAN:
    for ulangan in range(2):  # 2 ulangan per aktivitas
        for aksi in AKTIVITAS:
            t_mulai = t_host
            t_selesai = t_host + 10.0
            kondisi.append({
                "no": no,
                "partisipan": p,
                "aktivitas": aksi,
                "t_mulai_host": t_mulai,
                "t_selesai_host": t_selesai,
            })
            no += 1
            t_host = t_selesai + 2.0  # jeda 2 detik

label_path = out / "label.csv"
with open(label_path, "w", encoding="utf-8") as f:
    f.write("no,partisipan,aktivitas,t_mulai_host,t_selesai_host\n")
    for k in kondisi:
        f.write(
            f'{k["no"]},{k["partisipan"]},{k["aktivitas"]},'
            f'{k["t_mulai_host"]:.3f},{k["t_selesai_host"]:.3f}\n'
        )

print(f"label.csv: {len(kondisi)} kondisi ditulis ke {label_path}")

# --- Buat imu.csv ---
# 500 sampel per kondisi (50 Hz × 10 s), cukup untuk resample ke 10 fps
N_SAMPLE = 500
imu_rows = []

for k in kondisi:
    t_arr = np.linspace(k["t_mulai_host"], k["t_selesai_host"], N_SAMPLE, endpoint=False)
    aksi_idx = AKTIVITAS.index(k["aktivitas"])

    freq = 0.5 + aksi_idx * 0.3
    amp = 0.5 + aksi_idx * 0.2
    t_rel = t_arr - k["t_mulai_host"]

    ax = amp * np.sin(2 * np.pi * freq * t_rel) + rng.normal(0, 0.05, N_SAMPLE)
    ay = amp * np.cos(2 * np.pi * freq * t_rel) + rng.normal(0, 0.05, N_SAMPLE)
    az = 9.8 + (aksi_idx - 2.5) * 0.1 + rng.normal(0, 0.02, N_SAMPLE)
    gx = (amp * 0.5) * np.sin(2 * np.pi * freq * 1.5 * t_rel) + rng.normal(0, 0.02, N_SAMPLE)
    gy = (amp * 0.5) * np.cos(2 * np.pi * freq * 1.5 * t_rel) + rng.normal(0, 0.02, N_SAMPLE)
    gz = rng.normal(0, 0.01, N_SAMPLE)

    for i in range(N_SAMPLE):
        imu_rows.append((t_arr[i], ax[i], ay[i], az[i], gx[i], gy[i], gz[i]))

imu_path = out / "imu.csv"
with open(imu_path, "w", encoding="utf-8") as f:
    f.write("t_host,ax,ay,az,gx,gy,gz\n")
    for row in imu_rows:
        f.write(",".join(f"{v:.6f}" for v in row) + "\n")

print(f"imu.csv: {len(imu_rows)} baris ditulis ke {imu_path}")
print("Selesai. Data sintetis siap digunakan.")
