# Isyarat Mengaji AI

**Belajar huruf hijaiyah lewat gerakan tangan.** Tunjukkan isyarat ke kamera, lalu aplikasi mengenali hurufnya, menampilkan bentuk tulisannya, dan memutar suaranya secara langsung.

Isyarat Mengaji AI adalah aplikasi desktop yang membantu belajar mengaji dengan bahasa isyarat. Deteksi berjalan di komputer sendiri dengan model YOLOv5x yang dilatih khusus untuk isyarat hijaiyah.

![Tampilan aplikasi](docs/tampilan-aplikasi.png)

*Contoh tampilan dengan gambar referensi sebagai pengganti input webcam.*

## Fitur

- Deteksi isyarat hijaiyah dari webcam secara real-time
- Gambar huruf dan gerakan referensi untuk isyarat yang terdeteksi
- Suara pelafalan otomatis
- Nilai confidence dengan warna: hijau (≥ 80%), oranye (≥ 50%)
- Tampilan layar penuh dengan tombol besar

## Instalasi

Diuji di Windows 11 dengan Python 3.12. Butuh webcam dan [Git LFS](https://git-lfs.com) untuk mengunduh model (166 MB).

```powershell
git lfs install
git clone https://github.com/RifqiArchery/hiring-a-visually-impaired-person.git
cd hiring-a-visually-impaired-person

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Untuk GPU NVIDIA, pasang PyTorch versi CUDA setelahnya:

```powershell
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121 --force-reinstall --no-deps
```

## Menjalankan

```powershell
python main.py
```

Saat pertama dijalankan, aplikasi mengunduh kode YOLOv5 sehingga butuh internet.

| Tombol | Fungsi |
| --- | --- |
| Mulai | Menyalakan kamera dan deteksi |
| Stop | Menghentikan kamera dan suara |
| Reset | Memulai ulang kamera |
| Keluar / `Esc` | Menutup aplikasi |

## Panduan isyarat

<img src="docs/isyarat-hijaiyah.png" alt="Panduan isyarat huruf hijaiyah" width="600">

## Struktur folder

```text
├── main.py             aplikasi
├── main.spec           konfigurasi PyInstaller
├── requirements.txt
├── assets/
│   ├── huruf/          gambar huruf
│   ├── gerakan/        gambar isyarat
│   └── suara/          audio pelafalan
├── models/
│   └── sign.pt         model YOLOv5x (Git LFS)
└── docs/               gambar untuk README
```

## Membuat file .exe

```powershell
pip install pyinstaller
pyinstaller main.spec
```

Letakkan folder `assets` dan `models` di sebelah `main.exe`.

## Keterbatasan

- Model punya 32 label. Label `al`, `la`, dan `ya` belum punya gambar maupun suara, `toot` belum punya gambar, dan `khaa` belum punya gambar huruf.
- Akurasi bergantung pada pencahayaan, latar belakang, dan posisi tangan. Beberapa isyarat yang mirip masih bisa tertukar.

## Teknologi

Python, PyQt5, OpenCV, PyTorch, Pygame, dan [YOLOv5](https://github.com/ultralytics/yolov5) dari Ultralytics (AGPL-3.0).
