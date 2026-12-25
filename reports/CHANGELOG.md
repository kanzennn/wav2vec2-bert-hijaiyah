# CHANGELOG

## 2026-11-01 — TAHAP 1 (ekstraksi dan inventarisasi)

- Dataset diekstrak dari `Hijaiyah Letter Pronunciation Audio Dataset.zip` ke `data/raw/` (21.600 WAV) dan `data/labels/`.
  Hasil verifikasi ada di `reports/label_inventory.md`.
- Tidak ditemukan hasil lama konsep identifikasi huruf 36 kelas. Folder `reports/archive_letter_id/` dan `runs/archive_letter_id/` hanya berisi README.
- Ditemukan 1 rekaman identik (md5 `ce66fdfe...`, item `21t`, kasrah) yang ada di latih (`benar-11`) dan uji (`benar-12`, `benar-13`).
  **Keputusan user:** 5 salinan di data latih dikeluarkan lewat `data/labels/exclude_leakage.csv`. Data uji tidak diubah.
  Total rekaman terpakai: 21.586 (latih 17.275, uji 4.311).
- 18 md5 lintas fold di dalam data latih dibiarkan dan dicatat sebagai keterbatasan validasi silang.

## 2026-11-01 — TAHAP 2 (audit, label, anti-leakage, baseline MFCC + SVM)

- Paket `src/ta` (index, get_label, praproses, split + LIGO, audit, MFCC, SVM, train, evaluate) dan 21 unit test (label + anti-leakage), semuanya lolos.
- Audit: `reports/data_audit.md`. Panjang tetap 1,9 s (p99 durasi setelah trim di data latih = 1,870 s). 864 outlier durasi
  dicatat di `reports/outlier_durasi.csv`, belum ada yang dibuang. Temuan: durasi berbeda jauh antara Data Benar
  (median 0,95 s) dan Data Salah (0,61 s), sehingga ada risiko jalan pintas.
- Lipatan LIGO: 6 lipatan per huruf (varian ikut huruf dasar), latih = responden latih dengan item lain, uji = responden uji dengan item lipatan.
- Baseline `svm_mfcc` (run `20261101-225111_svm_mfcc_all`, commit 0a70379, tanpa augmentasi). Macro-F1 uji: S1 0,685, S3 0,665, T2 0,666;
  LIGO: 0,609 / 0,610 / 0,617. Baseline mayoritas sekitar 0,333.

## 2026-11-02 — Model klasik lanjutan (Random Forest, XGBoost)

- `make_model` mendukung `rf` dan `xgb`; config bisa punya `model.fixed` (parameter tetap) selain `model.grid`. Commit e708014.
- Run `20261101-234341_rf_mfcc_all` dan `20261102-004931_xgb_mfcc_all`, protokol sama dengan SVM (grid di CV fold 1-5, uji sekali, LIGO tanpa tuning ulang), tanpa augmentasi.
- Macro-F1 uji (RF / XGB / SVM): S1 0,695 / 0,689 / 0,685; S3 0,672 / 0,668 / 0,665; T2 0,674 / 0,662 / 0,666.
  LIGO pooled (RF / XGB / SVM): S1 0,629 / 0,624 / 0,609; S3 0,620 / 0,617 / 0,610; T2 0,626 / 0,611 / 0,617.
- Ketiga model klasik berbeda tipis (selisih uji di bawah 0,02, masih di dalam std antar-fold CV 0,02-0,06). Skor Data Salah tetap sekitar 0,52-0,58 untuk semua model.
- Parameter terbaik RF (max_depth None, min_samples_leaf 1) dan XGB (n_estimators 600, max_depth 6) ada di tepi grid, sama seperti SVM.

## 2026-11-02 — Deep learning: CNN dan CRNN (log-Mel)

- Fitur log-Mel 64 pita (25/10 ms, 64 x 191 untuk 1,9 s), normalisasi per pita dari frame valid data latih tiap run,
  frame padding = 0 dan diabaikan saat pooling (CNN: rata-rata waktu bermasker; CRNN: GRU di-pack). Commit ea8df55.
- Protokol per seed (42, 43, 44): CV fold 1-5 dengan early stopping (macro-F1, patience 8, maks 40 epoch);
  epoch akhir = median epoch terbaik CV; latih ulang di seluruh latih, uji sekali; LIGO dengan epoch yang sama.
  Hiperparameter belum di-tuning; tanpa augmentasi.
- Run `20261102-011321_cnn_mel_all` dan `20261102-025730_crnn_mel_all`. Macro-F1 uji (mean +- std 3 seed):
  CNN S1 0,665 +- 0,012, S3 0,605 +- 0,019, T2 0,705 +- 0,022; CRNN S1 0,726 +- 0,015, S3 0,722 +- 0,013, T2 0,744 +- 0,024.
  LIGO pooled: CNN 0,570 / 0,592 / 0,640; CRNN 0,669 / 0,629 / 0,651.
- CRNN terbaik di ketiga sifat (uji dan LIGO). CNN tidak lebih baik dari model klasik kecuali T2, dan S3-nya turun jauh dari CV (0,679) ke uji (0,605).
- Variasi antar-fold CV besar untuk deep learning (mis. CRNN S1: fold 1 0,596 sampai fold 3 0,858).

## 2026-11-02 — Jeda/lanjut untuk training deep learning

- `python -m ta.train --resume <run_dir>`: tiap unit (sifat, seed, cv/test/ligo, fold) disimpan ke `run_dir/units/` begitu selesai,
  model yang sedang dilatih di-checkpoint tiap epoch ke `run_dir/checkpoints/` (model, optimizer, scaler AMP, bobot terbaik, RNG).
  Resume memakai `config.yaml` dari run_dir dan menolak config/--task yang berbeda. Baris `reports/results.csv` dengan run_id yang sama diganti, tidak dobel.
- Diuji: smoke CNN yang dibunuh dua kali di tengah lalu dilanjutkan menghasilkan 10 berkas csv identik dengan run tanpa jeda.
- Run fine-tune wav2vec `20261102-083223_w2v_finetune_all` dimulai dengan kode sebelum fitur ini, jadi run itu belum bisa dilanjutkan bila dihentikan.

## 2026-11-09 — CLAUDE.md versi 5: XGBoost vs Wav2Vec2-BERT

- CLAUDE.md diganti ke versi 5 (judul "Peningkatan Klasifikasi Sifat Huruf Hijaiyah Menggunakan Wav2Vec2-BERT"; hanya dua model).
- **Keputusan user (2026-11-09):** SVM, RF, CNN, CRNN, wav2vec2-base beku, dan fine-tune wav2vec2-base (tidak selesai, mati setelah CV S1 seed 42)
  diarsipkan ke `runs/archive_out_of_scope/` dan `reports/archive_out_of_scope/`; kodenya dihapus dari `src/` (tetap di riwayat git).
  `data/raw_extract/` dihapus untuk menghemat disk. Outlier durasi tetap tidak dibuang.
- Baseline XGBoost (`20261102-004931_xgb_mfcc_all`) tetap dipakai: dilatih di split bawaan, grid dipilih lewat CV fold 1-5.
- Struktur kode: `models/xgboost_model.py`, `models/wav2vec_bert.py`, `features/raw.py` (fbank dari `SeamlessM4TFeatureExtractor` bawaan checkpoint).
- Checkpoint `facebook/w2v-bert-2.0` revisi `da985ba0987f70aaeb84a80f2851cfac8c697a7b` (model.safetensors) di `pretrained/` (tidak di-commit).
  Ditambah `transformers==4.51.3` dan `bitsandbytes==0.45.5`.
- Fine-tune seluruh lapisan agar muat di GPU 8 GB: bf16, gradient checkpointing, batch 8 x akumulasi 4, AdamW 8-bit, kepala linear dua kelas.
  Uji coba langkah tunggal: puncak memori GPU 6,2 GB, sekitar 0,6 s per langkah batch 8 (GPU tidak dipakai aplikasi lain).
- Masalah di smoke test: crash (access violation) saat menyalin bobot 2,3 GB ke RAM ketika RAM bebas hanya sekitar 3,5 GB, lalu CUDA out of memory
  karena aplikasi lain memakai sekitar 3,4 GB memori GPU. Perbaikan kode: bobot terbaik ditulis ke disk dan dimuat langsung ke GPU.
  Smoke test penuh belum lolos; perlu GPU dan RAM yang tidak dipakai aplikasi lain.
- Audit: cek responden (40 responden menjadi 37 `grup_cv`, tidak ada responden di dua fold/split) ditambahkan ke `reports/data_audit.md` dan tes anti-leakage.
- `python -m ta.evaluate --improvement` menulis `reports/improvement.csv` (macro-F1 dan akurasi Wav2Vec2-BERT dikurangi XGBoost per sifat, per fold).

## 2026-11-09 — Smoke Wav2Vec2-BERT lolos; protokol C dipilih user

- Smoke S1 (subset 10%, seed 42, 2 epoch) lolos CV, uji, dan 6 fold LIGO setelah perbaikan: model tiap unit dihapus
  (`del` + `gc.collect()` + `empty_cache()`) sebelum unit berikutnya memuat backbone baru. Sebelumnya run mati di LIGO fold 1 dengan
  `OSError 1455: paging file too small` (commit memori Windows habis). Memori proses sekarang stabil sekitar 3,5 GB antar-unit (dicatat di log).
- Waktu terukur sekitar 0,035–0,055 s per rekaman per epoch saat mesin tidak sibuk; epoch melambat 3–8x saat RAM sesak (swap).
  Perkiraan protokol penuh (3 sifat x 3 seed x CV+uji+LIGO, maks 10 epoch) sekitar 115 jam, jadi tidak realistis.
- **Keputusan user (2026-11-09): protokol C**, perkiraan sekitar 40 jam:
  `max_epochs` 6 (dari 10), `patience` 2 (dari 3); CV fold 1-5 hanya seed 42 (`cv_seeds`); uji akhir fold 0 tetap seed 42, 43, 44;
  LIGO hanya seed 42 (`ligo_seeds`). Jumlah epoch untuk uji dan LIGO semua seed = median epoch terbaik CV seed 42.
  Konsekuensi: peningkatan per fold CV memakai satu seed Wav2Vec2-BERT (XGBoost juga satu seed); variasi antar-seed hanya terlihat di data uji.

## 2026-11-18 — Run penuh Wav2Vec2-BERT selesai (protokol C)

- Run `runs/20261109-100209_w2v_bert_all` selesai: 42 unit (3 sifat x [5 CV + 3 uji + 6 LIGO]), dijeda/dilanjutkan berkali-kali dari checkpoint.
  Waktu per epoch sangat bervariasi (sekitar 10–69 menit); penyebab belum dipastikan (dugaan: VRAM hampir penuh sehingga driver memakai RAM sistem).
- Epoch akhir (median epoch terbaik CV seed 42): S1 3, S3 3, T2 4.
- `python -m ta.evaluate --improvement` -> `reports/improvement.csv`. Peningkatan macro-F1 (Wav2Vec2-BERT − XGBoost):
  uji S1 +0,100, S3 +0,094, T2 +0,116 (Wav2Vec2-BERT rata-rata 3 seed); CV S1 +0,131 ± 0,073, S3 +0,127 ± 0,067, T2 +0,118 ± 0,035;
  LIGO gabungan S1 +0,098, S3 +0,056, T2 +0,067.
- Catatan: skor CV Wav2Vec2-BERT optimistis (epoch dipilih pada fold validasi yang sama); skor uji adalah angka utama.
  Ablasi augmentasi belum dikerjakan.

## 2026-11-23/24 — v6: patch eksperimen lanjutan, XGBoost grid diperluas selesai

- CLAUDE.md v6 dan `eksperimen_tambahan.patch` diterapkan (commit 03a0b29): `freeze_backbone` + tes, `configs/xgb_mfcc_ext.yaml`,
  `configs/w2v_bert_frozen.yaml`, `src/ta/analysis.py`, hasil analisis awal di `reports/analysis/`. 32 tes lulus.
- Smoke lolos: `20261123-183731_xgb_mfcc_ext_all_smoke`, `20261123-183928_w2v_bert_frozen_S1_smoke`.
- Dua run XGBoost ext dihentikan user di tengah jalan (tidak bisa di-resume): `*_xgb_mfcc_ext_all_aborted`, tidak dipakai, tidak di-commit.
- **XGBoost grid diperluas** `runs/20261123-234403_xgb_mfcc_ext_all` (27 sel x 5 fold, seed 42; uji seed 42/43/44, hiperparameter sama):
  - Sel terpilih (rata-rata macro-F1 CV): S1 (600, 8, 0,05) CV 0,6878; S3 (600, 8, 0,05) CV 0,6626; T2 (1000, 8, 0,05) CV 0,7105.
  - Uji macro-F1 seed 42/43/44: S1 0,6949 / 0,6853 / 0,6955; S3 0,6783 / 0,6774 / 0,6777; T2 0,6639 / 0,6658 / 0,6651.
  - **Masih di tepi grid:** max_depth = 8 (nilai terbesar) untuk ketiga sifat, dan T2 juga n_estimators = 1000 (terbesar).
    Dicatat sebagai keterbatasan; grid tidak diperluas lagi (CLAUDE.md 10.2). Selisih ke sel terbaik kedua sangat kecil (≤ 0,0005).
  - Baris ditambahkan ke `reports/results.csv` dengan label model `xgb`/`mfcc` yang sama dengan baseline lama; `ta.evaluate --improvement`
    memilih run terakhir per (sifat, model, fitur), jadi **jangan jalankan ulang tanpa memisahkan label** (belum dijalankan ulang).

## 2026-11-26 s/d 2026-12-01 — v7: persiapan laptop teman, E2 disiapkan, E5 selesai

- CLAUDE.md v7 dipasang (d23c517), lalu direvisi 2026-12-01 agar sesuai alur kerja: kode dari GitHub, bahan dari Drive
  `01_bahan_training/`, hasil dikirim sebagai zip ke Drive `02_hasil_dari_teman/` (tanpa commit/push dari laptop teman);
  cache `interim/` boleh menggantikan zip dataset; environment dari `requirements-lock.txt`.
- **E2** (sensitivitas tanpa 26 berkas `-error`): opsi `data.exclude_flag_error` + `model.params_per_task` dan tes
  (c568487), config `configs/xgb_mfcc_ext_noerror.yaml` dengan sel terpilih E1. Smoke lolos di laptop Faiz. Run penuh
  dihentikan atas permintaan Faiz (`*_aborted`, tidak dipakai) dan akan dijalankan di laptop teman.
- **E5** (galat per huruf induk, 28 huruf): `item_errors` memakai `huruf_no` (2e4d59f); tabel 36 item lama di
  `reports/analysis/archive_36item/`. Dihitung dari run yang sama (XGBoost seed 42, w2v-BERT seed 42): tidak ada huruf yang
  CI-nya terpisah dari peringkat ke-6. Akan dihitung ulang otomatis di E6.
- Notebook `lanjut_training_laptop_lain.ipynb`: sel E0 (`reports/hardware_laptop.md`), sel E2, sel ukur 1 epoch E3
  (wajib lapor ke Faiz sebelum run penuh), sel 6 dikunci `FULL_RUN_APPROVED`, paket akhir 10.9 dengan SHA-256.
- E1 masih di tepi grid (dicatat sebagai keterbatasan, belum dikonfirmasi ulang Faiz).

## 2026-12-01 — Jalur Mac (Apple Silicon, MPS) untuk laptop teman

- Laptop teman ternyata Mac Apple Silicon (tanpa NVIDIA, jadi torch+cu124 dan bitsandbytes tidak bisa dipasang).
  **Keputusan Faiz:** E2 dan E3 boleh dijalankan di Mac.
- Dasar kode dari patch teman (`mps-support.patch`, diterapkan dan di-commit oleh Faiz), lalu diperbaiki:
  - device dipilih CUDA → MPS → CPU, dan `detect_device()` ikut, supaya metadata run tidak tertulis `cpu`;
  - `check_device` menolak config `adamw8bit` di luar CUDA, dan bf16 di MPS bila macOS < 14, sejak awal run;
  - autocast, state RNG, `empty_cache`, dan log memori mengikuti device aktif. Jalur CUDA tidak berubah.
- `configs/w2v_bert_frozen_mps.yaml` identik dengan `w2v_bert_frozen.yaml` kecuali `name` dan `optimizer: adamw`.
  Alasannya, kepala linear probe beku hanya 2.050 parameter, di bawah `min_8bit_size` 4096 milik AdamW8bit, jadi
  bitsandbytes pun memakai state 32-bit untuk kepala itu. Tes ada di `tests/test_mps.py`.
- E3 di Mac adalah **run baru** (`*_w2v_bert_frozen_mps_all`), bukan resume `20261123-190801_w2v_bert_frozen_all`.
  Tiga unit CV S1 dari laptop Faiz tidak dipakai.
- Keterbatasan:
  - bf16 di MPS tidak identik secara numerik dengan bf16 di CUDA;
  - model utama (CUDA) dan probe beku (MPS) dilatih di perangkat keras berbeda;
  - E4 di Mac tidak sebanding dengan GPU CUDA.
- `requirements-mac.txt` (versi sama dengan lockfile, torch 2.6.0 build Mac, tanpa bitsandbytes). Notebook mendeteksi Mac
  otomatis: instal, cek MPS dan macOS 14, E0, smoke + run baru + ukur 1 epoch (sel 5d), `caffeinate -w`, paket akhir.

## 2026-12-25 — Simpan otomatis ke Google Drive untuk training di Colab (masukan reviewer desk evaluation)

- `python -m ta.train ... --mirror <folder Drive>` menyalin log (`train.log`), hasil per unit, dan checkpoint per epoch ke
  Drive. `--resume <run_id> --mirror <folder>` memulihkan run dari Drive bila disk Colab sudah hilang (`src/ta/drive_sync.py`).
- Dua checkpoint terakhir per unit disimpan dengan SHA-256; salinan yang rusak dilewati dan dipakai yang sebelumnya.
- Notebook `notebooks/training_colab.ipynb`. Tanpa `--mirror`, perilaku training tidak berubah.
- Diuji di laptop: `tests/test_drive_sync.py`, dan run model mini yang dimatikan paksa lalu dilanjutkan dari folder mirror.
  **Belum diuji di Colab** dan belum dengan checkpoint ukuran penuh.
