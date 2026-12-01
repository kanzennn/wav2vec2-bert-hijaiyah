# Menjalankan training di laptop lain

Panduan singkat untuk teman yang membantu training. Aturan lengkapnya ada di `CLAUDE.md` (terutama bagian 4 dan 10). Kalau ada langkah yang gagal atau berbeda dari panduan ini, **berhenti dan kabari pemilik**; jangan mengubah config, split, atau seed sendiri.

Cara termudah adalah notebook `notebooks/lanjut_training_laptop_lain.ipynb`: E0 (spesifikasi laptop), E2 (XGBoost tanpa berkas `-error`), E3 (Wav2Vec2-BERT beku, dengan jeda ukur satu epoch), dan paket akhir, berurutan.

## 0. Alur kerja pemilik ↔ teman

| Arah | Lewat | Isi |
|---|---|---|
| Aturan dan kode: pemilik → teman | GitHub (`git clone` / `git pull`) | `CLAUDE.md`, `configs/`, `src/`, `tests/`, notebook. **Hanya pemilik yang mengubah dan commit.** Teman tidak mengedit apa pun di repo. |
| Bahan training: pemilik → teman | Drive `Training Model/01_bahan_training/` | model pretrained, cache `interim/`, folder run yang mau dilanjutkan. Teman hanya mengunduh. |
| Hasil: teman → pemilik | Drive `Training Model/02_hasil_dari_teman/` | `<run_id>_hasil_<tanggal>.zip` per run (tanpa checkpoint), dan di akhir `hasil_eksperimen_lanjutan_<tanggal>.zip` + SHA-256. Teman tidak commit atau push. |
| Serah terima di tengah jalan: teman → pemilik | Drive `Training Model/02_hasil_dari_teman/checkpoint_serah_terima/` | berkas `*.pt` dari unit yang belum selesai; hanya kalau training harus dilanjutkan di laptop pemilik |

Hanya **satu laptop** yang boleh menjalankan satu run dalam satu waktu. Setelah teman mengirim checkpoint serah terima, teman berhenti, dan baru pemilik yang melanjutkan (begitu juga sebaliknya).

## 1. Yang perlu dibawa

| Barang | Cara | Catatan |
|---|---|---|
| Kode | `git clone https://github.com/kanzennn/wav2vec2-bert-hijaiyah.git` | lewat git supaya commit hash tercatat di run; jangan salin folder `src/` secara manual |
| `data/labels/`, `data/splits/` | sudah ada di repo | jangan diubah |
| Model `pretrained/facebook-w2v-bert-2.0/` | Drive `Training Model/01_bahan_training/pretrained/` | revisi `da985ba`; **jangan unduh ulang dari Hugging Face**, supaya versinya pasti sama |
| Cache `data/interim/` (`trim16k_35ecb48e72/`, `features/w2vbert_fbank_27f82ee0d4/`) | Drive `Training Model/01_bahan_training/interim/` | opsional, tapi menghemat waktu dan membuat data mentah tidak perlu |
| Cache MFCC `data/interim/features/mfcc_fbf1f7a4cf.npz` + `.json` | Drive `Training Model/01_bahan_training/interim/features/` | untuk E2; kalau tidak dibawa, dihitung ulang dari cache audio (hasil sama) |
| Data mentah | zip dataset → `data/raw/Data Benar/`, `data/raw/Data Salah/` | hanya bila cache `data/interim/` tidak dibawa |
| Folder run yang mau dilanjutkan | Drive `Training Model/01_bahan_training/<run_id>/` → `runs/<run_id>/` | hanya untuk `--resume` |

Google Drive **hanya untuk transfer**. Salin semuanya ke SSD lokal (misalnya `D:\tugas-akhir`); **jangan jalankan training dari folder Google Drive yang sedang sync**, karena berkas besar yang sedang di-sync bisa rusak atau terkunci.

Data mentah, `pretrained/`, `data/interim/`, dan `checkpoints/` tidak boleh di-commit (sudah ada di `.gitignore`).

## 2. Siapkan environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
pip install -e . --no-deps
nvidia-smi
```

- Python harus **3.11**. torch harus build CUDA 12.4 (`2.6.0+cu124`); lockfile mengambilnya dari index PyTorch.
- GPU harus NVIDIA dengan dukungan bf16 (RTX seri 30/40 atau lebih baru).
- **VRAM kurang dari 8 GB:**
  - Untuk **run baru**: boleh menurunkan `train.batch_size` dan menaikkan `train.grad_accum` supaya batch efektif tetap 32 (misalnya 4 × 8). Lakukan perubahan ini di salinan config baru, lalu catat di `reports/CHANGELOG.md` (CLAUDE.md 10.3).
  - Untuk **run yang dilanjutkan dengan `--resume`** (E3 saat ini): config tidak boleh diubah, karena resume menolak config yang berbeda. Mengubah batch berarti memulai run E3 baru; itu keputusan pemilik. Kabari pemilik dulu.

## 3. Urutan menjalankan (CLAUDE.md v7 bagian 10)

Baca `reports/progress.md` dulu: E1 dan E5 sudah selesai di laptop pemilik, jadi **jangan dijalankan ulang**.

| Langkah | Notebook | Yang dilakukan | Setelahnya |
|---|---|---|---|
| E0 | sel 3b | tulis `reports/hardware_laptop.md` (OS, CPU, RAM, GPU, VRAM, disk, versi library) | **kirim isinya ke pemilik**, tunggu keputusan jalur (VRAM ≥ 8 GB: semua; < 8 GB atau tanpa NVIDIA: pemilik yang memutuskan) |
| Tes | sel 5b | `pytest` (semua tes harus lulus; manual: `pytest -p no:cacheprovider`) | kalau ada yang gagal, berhenti dan kabari pemilik |
| E2 | sel 5c | XGBoost tanpa 26 berkas `-error`, `--smoke` lalu `--task all` (CPU) | upload zip hasilnya |
| E3, ukur | sel 5d | lanjutkan run E3 sampai 1 epoch selesai lalu berhenti; cetak perkiraan total waktu sisa | **kirim perkiraannya ke pemilik dan tunggu persetujuan** (wajib tanya bila lebih dari 3 hari) |
| E3, penuh | sel 6 | `--resume` sampai selesai; set `FULL_RUN_APPROVED = True` dulu | upload zip (sel 8) |
| Paket akhir | sel 10 | `hasil_eksperimen_lanjutan_<tanggal>.zip` + SHA-256 (CLAUDE.md 10.9) | upload, kirim SHA-256 ke pemilik |

E4 (biaya komputasi) menyusul: skripnya (`src/ta/cost.py`) belum ada dan akan dikirim pemilik lewat GitHub.

Kalau tidak memakai notebook, jalankan `--smoke` dulu untuk config baru (subset kecil, 2 epoch), baru `--task all`. Run yang dilanjutkan (`--resume`) tidak perlu smoke.

**E2 (XGBoost tanpa 26 berkas `-error`, CPU, kurang dari 1 jam):** jalankan sebelum atau sesudah E3, jangan bersamaan. Di notebook `lanjut_training_laptop_lain.ipynb` ini sel 5c; perintah manualnya:

```powershell
python -m ta.train --config configs/xgb_mfcc_ext_noerror.yaml --smoke
python -m ta.train --config configs/xgb_mfcc_ext_noerror.yaml --task all
```

Hiperparameter sudah dikunci ke sel terpilih E1, jadi tidak ada grid ulang. Run XGBoost tidak bisa di-resume; kalau terhenti, ulangi dari awal. Zip folder `runs/<run_id>/` hasilnya (sel 5c membuatnya otomatis), lalu upload ke `02_hasil_dari_teman/`.

Untuk **melanjutkan run yang terhenti** (atau run yang dibawa dari laptop pemilik):

```powershell
python -m ta.train --resume runs/<run_id>
```

Selama training:
- Matikan sleep/hibernate, colokkan charger, dan tutup aplikasi lain yang memakai GPU (Discord, browser dengan akselerasi GPU, game).
- Training bisa dihentikan kapan saja (Ctrl+C); lanjutkan dengan `--resume`. Unit yang sudah selesai tidak diulang. Unit yang setengah jalan dilanjutkan dari checkpoint epoch terakhir.

## 4. Membawa hasil pulang

- **Teman:** buat zip `runs/<run_id>/` **tanpa** `checkpoints/` (beberapa MB), ditambah log training. Sel 8 notebook membuat zip ini dengan nama `<run_id>_hasil_<tanggal>.zip`. Upload zip itu ke Drive `Training Model/02_hasil_dari_teman/` tanpa mengganti namanya.
- **Setelah semua eksperimen di laptop teman selesai:** sel 10 membuat paket akhir `hasil_eksperimen_lanjutan_<tanggal>.zip` (run baru tanpa checkpoint, `reports/` yang dibuat di laptop teman, config, log) dan mencetak SHA-256-nya (CLAUDE.md 10.9). Upload ke `02_hasil_dari_teman/` dan kirim SHA-256 ke pemilik. Teman **tidak commit atau push** ke GitHub; jangan menghapus data, cache, atau checkpoint sebelum pemilik bilang boleh.
- **Kalau run belum selesai** dan harus dilanjutkan di laptop pemilik: sel 9 mengumpulkan `checkpoints/*.pt` (sekitar 2,3 GB per berkas). Upload berkas-berkas itu ke `02_hasil_dari_teman/checkpoint_serah_terima/`. Pemilik menaruhnya di `runs/<run_id>/checkpoints/`, lalu menjalankan `--resume`.
- **Pemilik:** ekstrak zip ke `runs/`. Unit yang sudah ada tidak berubah karena isinya sama; unit baru ikut masuk.
- **Jangan menimpa `reports/results.csv` milik pemilik.** Baris hasil run ada di `runs/<run_id>/results_rows.csv`; pemilik menggabungkannya dengan:

```powershell
$env:PYTHONPATH = "src"
python -c "import pandas as pd; from ta.evaluate import append_results; append_results(pd.read_csv('runs/<run_id>/results_rows.csv').to_dict('records'))"
```

  `append_results` membuang baris lama dengan `run_id` yang sama sebelum menambahkan baris baru, jadi aman dijalankan ulang.

## 5. Yang dicatat

- Metadata mesin tercatat otomatis: hostname, OS, Python, versi library, GPU, VRAM, driver, dan versi CUDA. Lokasinya:
  - run baru: `run_args.json`;
  - tiap kali run dilanjutkan: `run_args.json` → `resumes[]`;
  - tiap unit deep learning yang selesai: `units/*.json` → `machine`;
  - run yang selesai: `metrics.json`.
- Pemilik menambahkan entri di `reports/CHANGELOG.md`: tanggal, mesin, GPU, VRAM, driver/CUDA, versi torch, run_id, dan unit mana yang dilatih di mesin mana.
- CUDA tidak 100% deterministik antar-GPU. Jadi, **sebisa mungkin semua seed Wav2Vec2-BERT dalam satu eksperimen dijalankan di mesin yang sama**. Kalau sebuah run terpaksa dipindah di tengah jalan, catat di CHANGELOG unit mana yang dilatih di mesin mana, lalu sebutkan sebagai keterbatasan.
