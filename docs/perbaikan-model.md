# Rencana perbaikan model (setelah R1)

## Temuan dari uji nyata

Foto katsudon bergaya restoran (mangkuk, acar, teh, sumpit) tidak terdeteksi. `ml/scripts/probe_image.py` menunjukkan skor tertinggi Ramen 0,175, Gyudon 0,154, dan Katsudon hanya 0,018, semuanya di bawah `conf_threshold` 0,25. Model tidak salah menamai dengan yakin; ia tidak yakin sama sekali.

Dugaan penyebab (belum dibuktikan, urut menurut kemungkinan):

1. **Celah domain.** Data latih adalah foto kantin UEC 384 px. Foto web/restoran punya pencahayaan, sudut, dan pelengkap berbeda. Katsudon hanya punya 121 kotak latih dan 16 gambar test, jadi mAP50 0,858 di test tidak menjamin foto lain.
2. **Gambar latar terlalu banyak.** Train berisi ±29% gambar latar (rencana awal ±10%), padahal isinya makanan dari 232 kategori lain yang tidak berlabel. Model belajar bahwa "semangkuk makanan" bisa berarti latar, sehingga skornya turun untuk tampilan yang tidak biasa.
3. **Augmentasi bawaan terlalu lembut** untuk menjembatani celah domain.
4. **Kelas yang mirip** (donburi: katsudon, oyakodon, gyudon, tendon) bersaing memperebutkan skor.

## Urutan run (satu variabel per run, catat di `eksperimen.md`)

| Run | Perubahan | Perintah tambahan pada `train.py` | Yang diamati |
| --- | --- | --- | --- |
| R3 | Porsi latar ±10% | ubah `negative_fraction` di `data/data_policy.json`, bangun ulang dataset | recall MERAH, skor foto sulit |
| R5 | Augmentasi lebih kuat | `--hsv-s 0.8 --hsv-v 0.5 --scale 0.7 --mixup 0.1 --erasing 0.5 --degrees 8 --epochs 120 --patience 25` | mAP50 test, foto sulit |
| R6 | Bobot loss klasifikasi | `--cls 1.0` (dipasangkan dengan konfigurasi terbaik dari R3/R5) | tertukarnya donburi |
| R7 | Model lebih besar | `--model yolo11m.pt` (butuh waktu ±2–3× dan ONNX lebih lambat di CPU) | selisih mAP vs latensi web |
| R8 | **Data tambahan** | tambah ±30–50 foto web per kelas lemah, beri label di Roboflow/CVAT, gabungkan ke train | biasanya dampak terbesar |

R8 hampir pasti paling berpengaruh karena langsung menutup celah domain. Pilih foto berlisensi bebas (Unsplash, Pexels, Wikimedia Commons), pisahkan sebagian sebagai test baru "foto dunia nyata", dan **jangan** campurkan foto test ke train. Prioritas kelas: katsudon, kakuni, tonjiru, shogayaki (MERAH, recall rendah), lalu karaage dan grilled_salmon.

Contoh perintah R5 di Colab:

```
!python scripts/train.py --data configs/halallens.yaml --model yolo11s.pt \
    --imgsz 640 --epochs 120 --patience 25 --optimizer SGD \
    --hsv-s 0.8 --hsv-v 0.5 --scale 0.7 --mixup 0.1 --erasing 0.5 --degrees 8 \
    --name y11s_640_aug --project /content/drive/MyDrive/halallens/runs
```

## Setelah training

1. Evaluasi test dan per kelas dengan `eval_yolo.py`.
2. Pilih ulang `T_RED`, `T_UNSURE`, dan `conf_threshold` di **val** (`eval_status.py`), bukan di test. Menurunkan `conf_threshold` tanpa kalibrasi akan memunculkan kotak salah; di foto katsudon tadi ia akan mengeluarkan "Ramen" (kebetulan MERAH, tetapi namanya salah).
3. Cek foto sulit dengan `python scripts/probe_image.py foto.jpg`.
4. Ekspor ONNX dengan `export_onnx.py`, ganti `web/models/best.onnx`, dan perbarui `model_version`.

## Batas yang perlu jujur di paper

- Test UEC bukan foto dunia nyata. Laporkan juga hasil pada set foto web terpisah.
- Tidak ada jaminan akurasi 100%. Aplikasi sudah berlaku konservatif: bila ragu, ia tidak menyatakan HIJAU.
