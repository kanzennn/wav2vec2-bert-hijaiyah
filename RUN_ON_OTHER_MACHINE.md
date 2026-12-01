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
- GPU harus NVIDIA dengan dukungan bf16 (RTX seri 30/40 atau lebih baru). Untuk Mac Apple Silicon, lihat subbagian "Mac" di bawah.
- **VRAM kurang dari 8 GB:**
  - Untuk **run baru**: boleh menurunkan `train.batch_size` dan menaikkan `train.grad_accum` supaya batch efektif tetap 32 (misalnya 4 × 8). Lakukan perubahan ini di salinan config baru, lalu catat di `reports/CHANGELOG.md` (CLAUDE.md 10.3).
  - Untuk **run yang dilanjutkan dengan `--resume`** (E3 saat ini): config tidak boleh diubah, karena resume menolak config yang berbeda. Mengubah batch berarti memulai run E3 baru; itu keputusan pemilik. Kabari pemilik dulu.

### Mac (Apple Silicon, MPS)

GPU Mac bukan NVIDIA, jadi `torch+cu124` dan `bitsandbytes` tidak bisa dipasang. Jalur Mac disetujui pemilik pada 2026-12-01 (CLAUDE.md 10.3) untuk E2 dan E3. Syaratnya Mac Apple Silicon dengan macOS 14 atau lebih baru, dan RAM sebaiknya 16 GB atau lebih. Notebook mendeteksi Mac otomatis (`ON_MAC` di sel 1), jadi urutan selnya sama dengan bagian 3. Kalau tidak memakai notebook:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-mac.txt
pip install -e . --no-deps
python -c "import torch; print(torch.backends.mps.is_available())"   # harus True
```

- Device dipilih otomatis (CUDA, lalu MPS, lalu CPU); baris `device: mps` tercetak di awal training.
- E3 di Mac memakai `configs/w2v_bert_frozen_mps.yaml`. Isinya identik dengan config CUDA kecuali `name` dan `optimizer: adamw`; alasannya ada di header config, dan keduanya dicek oleh `tests/test_mps.py`.
  - Karena config berbeda, ini **run baru** (`*_w2v_bert_frozen_mps_all`), bukan `--resume` run CUDA. Folder run CUDA tidak perlu disalin.
  - Kalau config CUDA (`adamw8bit`) dijalankan di Mac, training langsung ditolak dengan pesan yang jelas.
  - Notebook sel 5d menjalankan `--smoke` dulu, memulai run baru, lalu mengukur satu epoch. Kirim perkiraan waktunya ke pemilik sebelum sel 6.
  - Manual: `python -m ta.train --config configs/w2v_bert_frozen_mps.yaml --task S1 --smoke`, lalu `--task all`, dan lanjutkan dengan `--resume runs/<run_id>`.
- Run Mac hanya bisa dilanjutkan di Mac, karena optimizer-nya berbeda dari config CUDA.
- E2 (XGBoost) tidak butuh GPU dan memakai config yang sama seperti di laptop lain.
- E4 (biaya komputasi) di Mac tidak sebanding dengan GPU CUDA (memori MPS berbagi dengan RAM); catat apa adanya.
- `amp_dtype: bf16` di MPS butuh macOS 14 atau lebih baru. Ini dicek di awal run, jadi tidak gagal di tengah training.
- Kalau `import xgboost` gagal karena `libomp.dylib` tidak ditemukan, pasang dengan `brew install libomp` (izin pemilik dulu; ini paket sistem, bukan pip).
- Mac jangan dibiarkan tidur: notebook memakai `caffeinate -w` selama training. Kalau manual, jalankan dengan `caffeinate -i python -m ta.train ...`. Tetap colok charger.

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
