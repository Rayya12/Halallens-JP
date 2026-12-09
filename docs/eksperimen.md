# Catatan Eksperimen HalalLens-JP

Satu run = satu perubahan variabel. Angka untuk laporan diambil dari **test set** (split `val` Hugging Face), bukan dari val. Ambang aplikasi (`T_RED`, `T_UNSURE`) dipilih di **val**, bukan test.

## Ringkasan run

| Run | Tanggal | Model | imgsz | Epoch (berhenti / terbaik) | GPU | mAP50 val | mAP50 test | mAP50-95 test | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R0 `y11s_test_5ep` | 2026-12-09 | yolo11s | 640 | 5 / – | Kaggle T4 | 0,000 | – | – | Tidak valid (bug skala bbox) |
| R1 `y11s_640` | 2026-12-09 | yolo11s | 640 | 89 / 69 | Colab T4 | 0,789 | **0,626** | **0,471** | **Dipakai** (`model_version: y11s_640_v1`) |

## Lingkungan

| Komponen | Versi |
| --- | --- |
| Ultralytics | 8.3.253 |
| PyTorch | 2.14.1+cu130 |
| Python | 3.13.16 |
| ONNX / ONNX Runtime | onnx 1.23.2, onnxruntime 1.32.0 |
| GPU training | NVIDIA Tesla T4 (15 GB), Google Colab |

## Dataset (sama untuk semua run setelah perbaikan bbox)

Sumber: `hieupth/uec256_384` (gambar 384×384, anotasi COCO). 24 kelas dari 42 kategori UEC (`data/classes.json`). Dibangun oleh `ml/scripts/prepare_data.py`, seed 42.

| Split | Asal | Gambar | Kotak | Gambar latar |
| --- | --- | --- | --- | --- |
| train | 90% split train HF | 6.716 | 5.565 | 1.980 |
| val | 10% split train HF (stratifikasi) | 524 | 629 | 0 |
| test | split val HF | 2.965 | 673 | 2.386 |

- Median ukuran kotak train: 288,0 × 222,7 px (pada gambar 384 px).
- 643 gambar yang berisi kategori daftar pantau babi sengaja tidak dipakai sebagai latar.
- Kelas dengan kotak train paling sedikit: fish_teriyaki (84), subuta (86), kakuni (88), yakitori (89).

## R0: `y11s_test_5ep` (tidak valid)

- **Tujuan:** uji cepat 5 epoch untuk memastikan pipeline berjalan.
- **Hasil:** `Instances=0`, `box_loss=0`, mAP 0 di semua epoch; `train_batch0.jpg` tanpa kotak.
- **Penyebab:** bbox COCO di `hieupth/uec256_384` sudah ternormalisasi 0–1, tetapi `convert_bbox` lama membaginya lagi dengan lebar/tinggi gambar. Median kotak jadi ±1 px @640, dan 100% kotak dibuang augmentasi Ultralytics (< 2 px).
- **Perbaikan:** `convert_bbox` menangani bbox ternormalisasi dan memotong kotak di tepi gambar; `check_box_sizes` menghentikan skrip jika median kotak < 4 px; tes `ml/tests/test_convert_bbox.py`. Commit: `62930ac`.

## R1: `y11s_640` (model yang dipakai)

### Konfigurasi

| Parameter | Nilai |
| --- | --- |
| Bobot awal | `yolo11s.pt` (pra-latih COCO) |
| imgsz | 640 |
| Epoch maks / patience | 100 / 20 |
| Batch | otomatis (`-1`) → 31 |
| Optimizer | SGD, lr0 0,01, momentum 0,937 |
| Augmentasi | bawaan Ultralytics (mosaic 1,0, close_mosaic 10, fliplr 0,5) |
| AMP / deterministic / seed | True / True / 42 |
| Lokasi run | `MyDrive/halallens/runs/y11s_640/` |

### Jalannya training

- Berhenti di epoch 89 karena *early stopping*; bobot terbaik (`best.pt`) dari **epoch 69**.
- Durasi: 3,3 jam di Colab T4.

### Metrik keseluruhan

| Split | Gambar | Kotak | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| val | 524 | 629 | 0,813 | 0,712 | 0,789 | 0,580 |
| **test** | 2.965 | 673 | 0,630 | 0,608 | **0,626** | **0,471** |

Selisih val–test wajar: val berasal dari split train HF yang mirip data latih, sedangkan test belum pernah dilihat model.

### Metrik test per kelas

| Kelas | Status | Gambar | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| katsudon | MERAH | 16 | 0,788 | 0,812 | 0,858 | 0,637 |
| tonkatsu | MERAH | 85 | 0,615 | 0,752 | 0,634 | 0,500 |
| gyoza | MERAH | 29 | 0,642 | 0,586 | 0,647 | 0,545 |
| shogayaki | MERAH | 11 | 0,557 | 0,273 | 0,350 | 0,239 |
| subuta | MERAH | 10 | 0,798 | 0,800 | 0,777 | 0,685 |
| kakuni | MERAH | 11 | 0,582 | 0,273 | 0,269 | 0,155 |
| tonjiru | MERAH | 11 | 0,341 | 0,231 | 0,293 | 0,277 |
| ramen | MERAH | 90 | 0,608 | 0,756 | 0,722 | 0,496 |
| mapo_tofu | MERAH | 11 | 0,496 | 0,818 | 0,643 | 0,590 |
| nikuman | MERAH | 19 | 0,562 | 0,579 | 0,478 | 0,320 |
| fish_teriyaki | KUNING | 11 | 0,521 | 0,545 | 0,639 | 0,388 |
| miso_soup | KUNING | 69 | 0,806 | 0,725 | 0,811 | 0,621 |
| tendon | KUNING | 14 | 0,774 | 0,857 | 0,947 | 0,692 |
| oyakodon | KUNING | 14 | 0,645 | 0,643 | 0,639 | 0,526 |
| gyudon | KUNING | 18 | 0,567 | 0,726 | 0,680 | 0,573 |
| karaage | KUNING | 14 | 0,389 | 0,429 | 0,378 | 0,300 |
| yakitori | KUNING | 11 | 0,702 | 0,455 | 0,577 | 0,449 |
| udon | KUNING | 26 | 0,753 | 0,820 | 0,792 | 0,591 |
| rice | HIJAU | 61 | 0,761 | 0,746 | 0,782 | 0,594 |
| sashimi | HIJAU | 26 | 0,736 | 0,577 | 0,695 | 0,567 |
| grilled_salmon | HIJAU | 19 | 0,444 | 0,474 | 0,475 | 0,346 |
| grilled_sanma | HIJAU | 17 | 0,831 | 0,578 | 0,753 | 0,346 |
| hiyayakko | HIJAU | 29 | 0,555 | 0,603 | 0,583 | 0,375 |
| green_salad | HIJAU | 47 | 0,637 | 0,523 | 0,606 | 0,491 |

### Kecepatan inferensi (T4, PyTorch)

| Split | Preprocess | Inferensi | Postprocess |
| --- | --- | --- | --- |
| val | 0,2 ms | 5,3 ms | 6,9 ms |
| test | 1,2 ms | 9,8 ms | 1,0 ms |

Kecepatan ONNX Runtime CPU di Next.js diukur terpisah di Fase 3.

### Ekspor

| Item | Nilai |
| --- | --- |
| File | `best.onnx` (36,2 MB), disalin ke `web/models/best.onnx` |
| Opset / simplify / dynamic | 12 / ya (onnxslim) / tidak (batch tetap 1) |
| Input / output | `images` (1, 3, 640, 640) / (1, 28, 8400) = 4 koordinat + 24 skor kelas |
| NMS bawaan | Tidak (NMS di TypeScript, class-agnostic IoU 0,45) |
| `model_version` di respons API | `y11s_640_v1` |

### Temuan

- **Empat dari enam kelas terlemah berstatus MERAH:** kakuni (recall 0,273), tonjiru (0,231), shogayaki (0,273), nikuman (0,579). Ini alasan utama aturan eskalasi MERAH (`T_RED`) di aplikasi.
- **tonjiru** diduga sering tertukar dengan **miso_soup** (KUNING). Perlu dicek di `confusion_matrix.png` test.
- Jumlah gambar test per kelas kecil (10–19 untuk banyak kelas), sehingga angka per kelas masih berfluktuasi.
- Gambar latar di train ±29%, di atas rencana ±10%.

### Artefak

- Run: `MyDrive/halallens/runs/y11s_640/` (`results.csv`, `results.png`, `confusion_matrix.png`, kurva PR, `weights/best.pt`, `weights/best.onnx`)
- Golden test: `web/tests/golden/golden.json` (10 gambar test, CPU, `agnostic_nms=True`, conf 0,25, IoU 0,45)
- Metrik test JSON: `ml/reports/metrics_yolo_test.json` *(belum dibuat)*

## Rencana run berikutnya

| Run | Perubahan (satu variabel) | Tujuan |
| --- | --- | --- |
| R2 | `imgsz 416` | Gambar sumber 384 px; cek apakah 640 memang perlu, training ±2× lebih cepat |
| R3 | Turunkan `negative_fraction` di `data/data_policy.json` agar gambar latar train ±10% (sekarang ±29%) | Cek efek porsi gambar latar terhadap recall |
| R4 | `yolo11n` | Baseline tercepat untuk CPU di web |

## Hal yang masih terbuka

- [ ] Simpan metrik test ke `ml/reports/metrics_yolo_test.json` dan Drive.
- [ ] Lengkapi golden test: pilih gambar yang punya deteksi (termasuk multi-kotak); saat ini 8 dari 10 gambar tanpa deteksi.
- [ ] Tentukan `T_RED` dan `T_UNSURE` di set val, simpan ke `data/thresholds.json`.
- [ ] Cek `confusion_matrix.png` test untuk pasangan tonjiru–miso_soup, katsudon–oyakodon–tendon, ramen–udon.
