# Rencana Pembuatan Aplikasi HalalLens-JP

Dec 7, 2026 · @Ben

## Ringkasan dan keputusan arsitektur

HalalLens-JP dibangun sebagai satu aplikasi Next.js (frontend + backend) yang menjalankan model YOLOv11 hasil ekspor ONNX langsung di Node.js, sedangkan Python hanya dipakai untuk menyiapkan data, melatih, mengekspor, dan mengevaluasi model. Dengan begitu tidak perlu server Python terpisah saat aplikasi berjalan.

Keputusan utama:

- **Inferensi di Next.js lewat `onnxruntime-node`.** Model dilatih di Python/Colab, diekspor ke `best.onnx`, lalu dimuat sekali di Route Handler `POST /api/detect` (runtime Node.js, bukan Edge).
- **Status halal tidak dilatih sebagai kelas.** Sesuai proposal, model hanya mengenali 24 nama hidangan; status MERAH/KUNING/HIJAU dan alasannya diambil dari satu file basis pengetahuan `data/halal_kb.json`.
- **Satu sumber kebenaran untuk kelas dan status.** `data/classes.json` dan `data/halal_kb.json` dibaca oleh skrip evaluasi Python dan oleh aplikasi web, sehingga angka evaluasi dan perilaku aplikasi tidak bisa berbeda.
- **Grounding DINO hanya dijalankan offline di Python** sebagai pembanding zero-shot. Hasil perbandingannya ditampilkan di halaman `/evaluasi` aplikasi dari file JSON, bukan dijalankan live.
- **Keselamatan didahulukan.** Post-processing ditulis sendiri di TypeScript supaya bisa menerapkan aturan eskalasi: jika skor kelas MERAH pada sebuah kotak cukup tinggi meskipun bukan kelas teratas, hidangan ditandai "perlu dicek" alih-alih HIJAU. Ini langsung mendukung metrik recall MERAH di proposal.
- **Demo memakai Next.js, bukan Streamlit.** Fitur yang dijanjikan proposal untuk demo (unggah foto/kamera, tolak file bukan gambar, label "tidak yakin" untuk confidence rendah) dipindahkan ke web ini.

&#91;embedded content: arsitektur · jalur offline Python dan jalur online Next.js\]

Kedua jalur hanya bertemu di dua titik, yaitu file `best.onnx` dan folder `data/`, sehingga web bisa dikerjakan sambil menunggu training selesai.

## Tech stack dan struktur repo

Semua kode ada di satu repo Git dengan dua folder kerja (`ml/` dan `web/`) dan satu folder data bersama (`data/`).

| Lapisan | Pilihan | Catatan |
| --- | --- | --- |
| Web (FE + BE) | Next.js 16 (App Router), TypeScript, Tailwind CSS | Versi stabil terbaru saat ini 16.5; butuh Node.js 20.9+ |
| Inferensi | `onnxruntime-node` + `sharp` | `sharp` untuk decode, validasi, dan letterbox gambar |
| Validasi input | `zod` + cek metadata `sharp` | Tolak file bukan gambar dan file > 10 MB |
| Tes web | Vitest (unit), Playwright (e2e, opsional) | Golden test: hasil TS harus cocok dengan hasil Python |
| Training | Python 3.11, `ultralytics` (YOLO11), Google Colab GPU | Bobot awal `yolo11s.pt` pra-latih COCO |
| Pembanding | Grounding DINO via Hugging Face `transformers` | Zero-shot, prompt nama hidangan |
| Evaluasi | `pycocotools` / validator Ultralytics, `pandas` | Output JSON untuk halaman `/evaluasi` |
| Agen koding | OpenCode (agen Plan + Build) | Instruksi proyek di `AGENTS.md` |

```text
halallens-jp/
├─ AGENTS.md              # aturan proyek untuk OpenCode
├─ opencode.json          # konfigurasi agen & izin
├─ .opencode/agents/      # agen kustom (mis. reviewer)
├─ docs/                  # proposal, keputusan, catatan fase
├─ data/
│  ├─ classes.json        # 24 kelas: id, key, display_name, uec_ids
│  ├─ uec256_categories.csv # 256 kategori UECFOOD-256 (nama + id)
│  ├─ data_policy.json    # seed, porsi negatif, daftar pantau babi, min kotak
│  └─ halal_kb.json       # status + alasan + teks Jepang per kelas
├─ ml/
│  ├─ requirements.txt
│  ├─ configs/halallens.yaml   # dataset YOLO (path + names)
│  ├─ datasets/splits/     # daftar file per split (di-commit, tanpa gambar)
│  ├─ scripts/
│  │  ├─ prepare_data.py   # COCO -> YOLO, filter 24 kelas, split
│  │  ├─ train.py
│  │  ├─ export_onnx.py
│  │  ├─ make_golden.py    # output referensi untuk tes TS
│  │  ├─ eval_yolo.py
│  │  ├─ eval_gdino.py
│  │  └─ eval_status.py    # recall MERAH + akurasi status
│  ├─ notebooks/colab_train.ipynb
│  └─ reports/             # metrics JSON + gambar kualitatif
└─ web/
   ├─ app/
   │  ├─ page.tsx          # unggah / kamera + hasil
   │  ├─ evaluasi/page.tsx # tabel YOLO vs Grounding DINO
   │  └─ api/detect/route.ts
   ├─ lib/inference/       # session, preprocess, postprocess, nms
   ├─ lib/halal/           # lookup status + aturan eskalasi
   ├─ components/          # ImageCanvas, DishCard, StatusBadge
   ├─ models/best.onnx     # hasil ekspor (Git LFS atau diunduh)
   └─ tests/golden/        # gambar + JSON dari make_golden.py
```

## Fase 0: setup repo dan OpenCode

Fase ini selesai jika repo kosong sudah punya `AGENTS.md`, `opencode.json`, dan kerangka folder, serta OpenCode bisa menjalankan `npm run build` di `web/` tanpa error.

- [x] Buat repo `halallens-jp`, inisialisasi Git, tambahkan `.gitignore` (Python, Node, `*.pt`, `datasets/`, `runs/`).
- [x] Jalankan `opencode` di root repo, hubungkan provider model dengan `/connect`, lalu `buat AGENTS.md (pakai /init jika muncul saat mengetik /, atau langsung salin draf di bawah)`.
- [x] Ganti isi `AGENTS.md` dengan draf di bawah (lalu sesuaikan).
- [x] Tambahkan `opencode.json` dan agen `reviewer` read-only.
- [x] Dengan agen Build, buat kerangka `web/` (`create-next-app` TypeScript + Tailwind + App Router) dan `ml/` (requirements + folder skrip).
- [x] Commit pertama.

Cek versi OpenCode Anda (`opencode --version`). Dokumentasi resminya kini punya versi V1 dan V2, dan format konfigurasi agen bisa sedikit berbeda antarversi.

**Draf `AGENTS.md`:**

```markdown
# HalalLens-JP

Deteksi hidangan Jepang (YOLOv11, 24 kelas UECFOOD-256) + status halal MERAH/KUNING/HIJAU dari basis pengetahuan.

## Struktur
- web/  Next.js 16 App Router (TypeScript). Inferensi ONNX di app/api/detect/route.ts (runtime nodejs).
- ml/   Python 3.11 + ultralytics. Data, training, ekspor, evaluasi.
- data/ classes.json dan halal_kb.json = SATU-SATUNYA sumber kelas & status. Dipakai web dan ml.

## Perintah
- web: cd web && npm run lint && npm run typecheck && npm test && npm run build
- ml:  cd ml && python -m pytest -q

## Aturan wajib
- Jangan mengubah status atau alasan di data/halal_kb.json tanpa persetujuan eksplisit pengguna.
- Jangan pernah menurunkan status MERAH. Jika ragu, pilih status yang lebih ketat.
- Urutan kelas di classes.json harus sama dengan urutan `names` saat training. Jangan diurutkan ulang.
- Training dijalankan pengguna di Colab. Agen hanya menulis skrip/notebook, tidak menjalankan training.
- Jangan commit dataset, runs/, atau file *.pt.
- Sebuah tugas dianggap selesai hanya jika perintah cek di atas lulus. Tulis tes dulu untuk logika inferensi.
- Postprocess TS harus cocok dengan web/tests/golden (toleransi box 2 px, skor 0.01).

## Gaya
- TypeScript strict, tanpa `any`. Fungsi murni di lib/, komponen tipis.
- Teks UI dalam Bahasa Indonesia.
```

**Draf `opencode.json`** (agen Build diminta konfirmasi sebelum perintah yang berisiko):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "instructions": ["docs/rencana.md"],
  "agent": {
    "build": {
      "permission": {
        "bash": {
          "*": "ask",
          "npm run *": "allow",
          "npx vitest*": "allow",
          "git status": "allow",
          "git diff*": "allow"
        }
      }
    }
  }
}
```

**Agen reviewer** di `.opencode/agents/reviewer.md`:

```markdown
---
description: Meninjau perubahan kode HalalLens-JP tanpa mengedit file
mode: subagent
permission:
  edit: deny
---
Tinjau diff terakhir. Fokus: (1) apakah ada jalur kode yang bisa membuat hidangan MERAH tampil HIJAU, (2) konsistensi urutan kelas dengan data/classes.json, (3) validasi input di /api/detect, (4) tes yang hilang. Beri temuan berurutan dari yang paling berbahaya.
```

## Fase 1: data UECFOOD-256 dan training YOLOv11

Fase ini menghasilkan `best.pt` dan `best.onnx` untuk 24 kelas, beserta split train/val/test yang bisa diulang dengan seed tetap. Agen menulis skripnya; Anda menjalankan training di Colab.

**Fakta dataset yang perlu diperhatikan.** Versi Hugging Face `hieupth/uec256_384` berformat COCO, dengan 25.930 gambar train dan 2.967 gambar val (total 28.897, sesuai proposal). Isinya dua zip (`images.zip`, `annotations.zip`, sekitar 1,41 GB), dan viewer bawaan Hugging Face error, jadi unduh file mentahnya, jangan pakai `datasets.load_dataset`. Halaman itu tidak mencantumkan lisensi; ikuti lisensi UECFOOD-256 asli (research only) dan jangan unggah ulang dataset ke repo publik.

Langkah `prepare_data.py`:

1. Unduh dan ekstrak kedua zip ke `ml/datasets/raw/` (di Colab: ke Google Drive supaya tidak hilang).
2. Baca `categories` COCO, petakan ke 24 kelas di `data/classes.json` melalui `uec_ids` (satu kelas boleh memuat beberapa id). Gagal keras (raise) jika ada `uec_id` di `classes.json` yang tidak ditemukan di anotasi.
3. Gabungkan entri gambar yang sama (berdasarkan hash isi file; `--no-hash` memakai nama file dan lebih cepat), karena di UECFOOD-256 foto multi-hidangan muncul di lebih dari satu kategori. Kumpulkan semua kotaknya ke satu gambar.
4. Buang kotak kelas di luar 24 kelas. Gambar yang tidak tersisa kotaknya dibuang, **kecuali** kategorinya tidak termasuk daftar pantau babi di `data/data_policy.json`; dari gambar itu simpan maksimal `negative_fraction` (10%) sebagai latar (negatif). Ini mencegah model belajar bahwa potongan babi berbalut tepung adalah latar belakang.
5. Konversi kotak COCO `[x, y, w, h]` piksel ke format YOLO `class cx cy w h` ternormalisasi.
6. Split: val asli HF menjadi **test**; train asli dibagi 90/10 menjadi **train/val**, stratifikasi per kelas dominan, `seed=42`. Simpan daftar file per split ke `ml/datasets/splits/*.txt` dan commit file daftar itu (bukan gambarnya).
7. Tulis `configs/halallens.yaml` dengan `names` yang urutannya persis sama dengan `classes.json`.
8. Cetak statistik: jumlah gambar dan kotak per kelas per split. Simpan ke `ml/reports/data_stats.json`.
9. Jalankan `prepare_data.py --stats-only` dulu untuk memastikan tidak ada kelas di bawah `min_boxes_per_class` (80 kotak). Gerbang ini wajib lulus sebelum training; mengganti kelas butuh persetujuan pengguna.

Training di Colab (`train.py` / notebook):

```python
from ultralytics import YOLO

model = YOLO("yolo11s.pt")  # pra-latih COCO
model.train(
    data="configs/halallens.yaml",
    imgsz=640, epochs=100, patience=20,
    batch=-1,            # auto sesuai VRAM
    seed=42, deterministic=True,
    project="/content/drive/MyDrive/halallens/runs", name="y11s_640",
)
model.val(split="test")  # angka untuk laporan
```

Eksperimen yang layak dicoba (satu variabel per run, catat di `docs/eksperimen.md`):

| Run | Model | imgsz | Tujuan |
| --- | --- | --- | --- |
| A | yolo11n | 640 | Baseline tercepat |
| B | yolo11s | 640 | Kandidat utama |
| C | yolo11s | 416 | Gambar sumber 384 px, cek apakah 640 memang perlu |
| D | yolo11m | 640 | Hanya jika B jauh dari target dan waktu Colab cukup |

Ekspor setelah model terbaik dipilih:

```python
YOLO("best.pt").export(format="onnx", imgsz=640, opset=12, simplify=True, dynamic=False)
```

Ekspor tanpa NMS bawaan supaya aplikasi menerima skor semua kelas per kotak (output `[1, 4+24, 8400]`). Skor itu dibutuhkan untuk aturan eskalasi MERAH di Fase 3. Terakhir, `make_golden.py` menjalankan `best.onnx` lewat Ultralytics pada \~10 gambar test dan menyimpan hasilnya ke `web/tests/golden/` sebagai acuan tes TypeScript.

## Fase 2: basis pengetahuan halal 24 kelas

Fase ini menghasilkan `data/classes.json` dan `data/halal_kb.json` yang final dan sudah Anda tinjau sendiri. Fase ini dikerjakan paralel dengan Fase 1, karena `prepare_data.py` butuh daftar kelasnya.

Daftar kelas di `data/classes.json` sudah final dan diverifikasi terhadap `data/uec256_categories.csv` (256 kategori UECFOOD-256). Komposisi proposal dipertahankan: 10 MERAH, 8 KUNING, 6 HIJAU. Satu kelas boleh memuat beberapa `uec_ids`:

- **Tonkatsu** memakai 56 sirloin cutlet, 139 pork loin cutlet, dan 140 pork fillet cutlet. Kategori 174 `pork cutlet` ada di kelompok Taiwan (di antara 173 `beef noodle soup` dan 175 `minced pork rice`), jadi itu pork chop Taiwan, bukan tonkatsu; tetap digabung karena sama-sama babi berbalut tepung goreng. 83 `cutlet curry`, 142 `ham cutlet`, dan 143 `minced meat cutlet` ikut digabung; 112 `kushikatsu` tidak.
- **Ramen** memuat 23 `ramen noodle`, 96 `dipping noodles`, 111 `tanmen`, 115 `champon`, 24 `beef noodle`, dan 173 `beef noodle soup` — semuanya mi berkuah, status ketat MERAH.
- **Udon** memuat 20 `udon noodle` + 21 `tempura udon`.
- Penggabungan setara lainnya: gyoza 42+156, nikuman 81+212, sashimi 48+76, salmon 46+250, hiyayakko 70+136, salad 87+154.

Alasan penggabungan: kategori yang mirip tetapi tidak dipakai akan menjadi contoh latar belakang, sehingga model belajar bahwa hidangan itu "bukan apa-apa" dan kotak MERAH jadi tidak terdeteksi. Yang **tidak** boleh digabung karena statusnya berbeda: 141 `chicken cutlet` (KUNING) tidak masuk tonkatsu, 36 `miso soup` (KUNING) tidak masuk 90 `pork miso soup` (MERAH). Pasangan seperti itu justru alasan aturan eskalasi MERAH di Fase 3.

Gerbang jumlah kotak (≥ 80) dinilai per kelas gabungan, bukan per `uec_id`, memakai `ml/reports/data_stats.json`.

Daftar pantau babi untuk langkah 4 Fase 1 disimpan di `data/data_policy.json` (`negative_exclude_uec_ids`): 83, 122, 112, 142, 143, 156, 169, 173, 174, 175, 194, 195, 198, 212. Gambar yang seluruh kotaknya dari kategori ini tidak boleh dipakai sebagai latar (negatif). File itu juga menyimpan `seed`, `negative_fraction`, `train_val_fraction`, dan `min_boxes_per_class`.

| Status | Kelas (`key`) | `uec_ids` | Nama kategori UEC | Alasan singkat |
| --- | --- | --- | --- | --- |
| MERAH | `katsudon` | 5 | pork cutlet on rice | Potongan babi goreng tepung di atas nasi |
| MERAH | `tonkatsu` | 56, 83, 139, 140, 142, 143, 174 | sirloin/loin/fillet cutlet, cutlet curry, ham cutlet, minced meat cutlet, pork cutlet | Daging babi goreng tepung |
| MERAH | `gyoza` | 42, 156 | jiaozi, fried pork dumplings served in soup | Isi umumnya daging babi cincang |
| MERAH | `shogayaki` | 63 | ginger pork saute | Tumis daging babi jahe |
| MERAH | `subuta` | 51 | sweet and sour pork | Babi asam manis |
| MERAH | `kakuni` | 74 | simmered pork | Perut babi rebus |
| MERAH | `tonjiru` | 90 | pork miso soup | Sup miso berisi babi |
| MERAH | `ramen` | 23, 24, 96, 111, 115, 173 | ramen noodle, beef noodle, dipping noodles, tanmen, champon, beef noodle soup | Kuah umumnya tulang babi, topping chashu |
| MERAH | `mapo_tofu` | 64 | spicy chili-flavored tofu | Umumnya memakai babi cincang |
| MERAH | `nikuman` | 81, 212 | steamed meat dumpling, ball shaped bun with pork | Isi umumnya daging babi |
| KUNING | `fish_teriyaki` | 44 | teriyaki grilled fish | Saus teriyaki memakai mirin |
| KUNING | `miso_soup` | 36 | miso soup | Dashi dan miso bisa mengandung alkohol |
| KUNING | `tendon` | 10 | tempura bowl | Saus tare bermirin, minyak bisa dipakai bersama |
| KUNING | `oyakodon` | 4 | chicken-'n'-egg on rice | Ayam belum tentu disembelih halal, kuah bermirin |
| KUNING | `gyudon` | 92 | beef bowl | Sapi belum tentu halal, kuah bermirin dan sake |
| KUNING | `karaage` | 55 | fried chicken | Ayam belum tentu halal, marinasi sake |
| KUNING | `yakitori` | 65 | yakitori | Saus tare bermirin, daging belum tentu halal |
| KUNING | `udon` | 20, 21 | udon noodle, tempura udon | Kuah dashi dan mirin |
| HIJAU | `rice` | 1 | rice | Tanpa daging atau alkohol |
| HIJAU | `sashimi` | 48, 76 | sashimi, sashimi bowl | Ikan mentah, cek kecap asinnya |
| HIJAU | `grilled_salmon` | 46, 250 | grilled salmon, baked salmon | Ikan panggang garam |
| HIJAU | `grilled_sanma` | 49 | grilled pacific saury | Ikan panggang garam |
| HIJAU | `hiyayakko` | 70, 136 | cold tofu, yudofu | Tahu dingin, cek sausnya |
| HIJAU | `green_salad` | 87, 154 | green salad, Caesar salad | Sayur segar, cek dressing-nya |

Skema `data/classes.json` (urutan array = urutan `names` training, jangan diurutkan ulang):

```json
[
  { "id": 0, "key": "katsudon", "display_name": "Katsudon", "uec_ids": [5] },
  {
    "id": 1,
    "key": "tonkatsu",
    "display_name": "Tonkatsu",
    "uec_ids": [56, 83, 139, 140, 142, 143, 174]
  }
]
```

Skema `data/halal_kb.json` (hanya status dan teks; id dan nama tidak diduplikasi):

```json
{
  "katsudon": {
    "status": "MERAH",
    "reason": "Potongan babi goreng tepung di atas nasi.",
    "name_ja": "カツ丼",
    "ask_staff": "豚肉は入っていますか？"
  }
}
```

`ml/tests/test_data.py` mengunci: 24 kelas, id 0–23, key unik, setiap `uec_id` ada di CSV dan tidak dipakai dua kelas, himpunan key kedua file sama, serta status hanya MERAH/KUNING/HIJAU dengan komposisi 10/8/6.

Field `name_ja` dan `ask_staff` (pertanyaan dalam bahasa Jepang yang bisa ditunjukkan ke pelayan) adalah tambahan kecil yang berguna untuk pengguna yang tidak bisa membaca bahasa Jepang. Aplikasi juga perlu menampilkan catatan tetap bahwa status ini perkiraan berbasis tampilan visual, bukan sertifikasi halal.

## Fase 3: aplikasi Next.js

Fase ini menghasilkan web yang menerima foto, mengembalikan kotak + nama + status + alasan per hidangan, dan lulus golden test terhadap hasil Python. Kerjakan backend dulu dengan model dummy (`yolo11n.onnx` COCO) supaya tidak menunggu training selesai, lalu ganti ke `best.onnx`.

### Kontrak API `POST /api/detect`

Request: `multipart/form-data` dengan field `image`. Error: `400` jika bukan gambar (dicek dengan `sharp().metadata()`, bukan dari ekstensi), `413` jika lebih dari 10 MB.

```json
{
  "image": { "width": 1280, "height": 960 },
  "dishes": [
    {
      "box": [312, 140, 780, 610],
      "class_key": "katsudon",
      "display_name": "Katsudon",
      "confidence": 0.87,
      "status": "MERAH",
      "reason": "Potongan babi goreng tepung di atas nasi.",
      "uncertain": false,
      "escalated": false
    }
  ],
  "worst_status": "MERAH",
  "model_version": "y11s_640_v1",
  "latency_ms": 184
}
```

### Pipeline inferensi (`web/lib/inference/`)

1. **Session**: muat `models/best.onnx` sekali (singleton di level modul) dengan `onnxruntime-node`.
2. **Preprocess**: `sharp` memutar gambar sesuai EXIF, letterbox ke 640×640 dengan padding abu-abu 114, lalu diubah ke `Float32Array` CHW dibagi 255.
3. **Run**: output `[1, 28, 8400]` (4 koordinat + 24 skor kelas per kandidat).
4. **Postprocess**: ambil kelas teratas, buang skor < 0,25, ubah `cx,cy,w,h` ke `x1,y1,x2,y2`, kembalikan ke koordinat foto asli (balik letterbox), lalu NMS IoU 0,45 class-agnostic (satu hidangan = satu kotak). `make_golden.py` harus memakai `agnostic_nms=True` agar sebanding.
5. **Status** (`web/lib/halal/`): ambil status dari `halal_kb.json`, lalu terapkan dua aturan keselamatan:
   - **Eskalasi MERAH**: jika kelas teratas bukan MERAH tetapi skor kelas MERAH mana pun pada kotak itu ≥ `T_RED`, status naik menjadi minimal KUNING dengan alasan "mirip {hidangan berbabi}" dan `escalated: true`.
   - **Tidak yakin**: jika confidence < `T_UNSURE`, kotak diberi label "tidak yakin" dan tidak pernah ditampilkan HIJAU.

`T_RED` dan `T_UNSURE` dipilih di set **val** (bukan test) untuk memaksimalkan recall MERAH dengan penurunan akurasi status yang masih bisa diterima. Simpan nilainya di `data/thresholds.json`.

### Antarmuka

- Halaman utama: unggah lewat drag-and-drop, atau kamera di HP lewat `<input type="file" accept="image/*" capture="environment">`.
- `ImageCanvas`: foto dengan kotak berwarna sesuai status (merah, kuning, hijau, abu-abu untuk "tidak yakin").
- `DishCard` per hidangan: nama Indonesia + Jepang, status, alasan, confidence, dan tombol "Tanya pelayan" yang menampilkan kalimat `ask_staff`.
- Banner ringkasan dengan status terburuk di nampan, plus catatan bahwa hasil bukan sertifikasi halal.
- Halaman `/evaluasi`: tabel YOLO vs Grounding DINO dan contoh berhasil/gagal dari `ml/reports/`.

### Tes

- Unit (Vitest): matematika letterbox, NMS, aturan eskalasi, aturan tidak yakin.
- Golden: untuk tiap gambar di `tests/golden/`, hasil TS sama dengan Python (toleransi kotak 2 px, skor 0,01).
- API: file teks → 400, file 11 MB → 413, foto valid → 200 dengan skema yang benar.

### Deploy

Paling sederhana: `output: "standalone"` di `next.config.ts`, lalu Docker ke Railway, Render, atau VPS. `onnxruntime-node` memakai binary native; jika bundler mengeluh, tambahkan ke `serverExternalPackages`. Vercel mungkin bisa, tetapi cek dulu batas ukuran fungsi serverless terhadap ukuran binary ONNX Runtime + model.

## Fase 4: pembanding Grounding DINO dan evaluasi tiga lapis

Fase ini menghasilkan `ml/reports/metrics.json` berisi angka deteksi dan status untuk YOLOv11 dan Grounding DINO pada test set yang sama, plus galeri contoh kualitatif. Semua skrip berjalan di Colab.

**Grounding DINO zero-shot (`eval_gdino.py`).** Muat `IDEA-Research/grounding-dino-tiny` (lalu `-base` jika GPU cukup) lewat `AutoModelForZeroShotObjectDetection` di `transformers`. Prompt berisi 24 nama kelas huruf kecil yang dipisah titik, misalnya `"pork cutlet on rice . jiaozi . miso soup ."`. Petakan frasa hasil deteksi kembali ke id kelas, lalu simpan prediksi dalam format COCO results. Pakai ambang skor rendah (mis. 0,1) agar kurva mAP lengkap. Uji dua varian prompt: nama UEC asli dan nama deskriptif (`"katsudon, pork cutlet rice bowl"`), lalu laporkan keduanya.

**Lapis 1, deteksi (`eval_yolo.py`, `eval_gdino.py`).** Hitung mAP@0.5 dan mAP@0.5:0.95 dengan `pycocotools` pada ground truth test yang sama untuk kedua model, ditambah precision dan recall per kelas. Catat juga waktu inferensi per gambar di GPU yang sama.

**Lapis 2, status (`eval_status.py`).** Cocokkan tiap kotak ground truth dengan prediksi (IoU ≥ 0,5, greedy berdasarkan confidence), lalu terapkan aturan status yang sama dengan aplikasi (KB + eskalasi + tidak yakin, membaca `data/thresholds.json`).

- **Recall MERAH** = kotak MERAH yang diprediksi berstatus MERAH ÷ semua kotak MERAH.
- **MERAH lolos** = kotak MERAH yang tidak terdeteksi atau tampil HIJAU ÷ semua kotak MERAH. Ini metrik keselamatan utama: targetnya sekecil mungkin.
- **Akurasi status per hidangan**, ditambah matriks konfusi 3 status + "tidak terdeteksi".
- Laporkan dengan dan tanpa aturan eskalasi, untuk menunjukkan efek aturan itu.

**Lapis 3, kualitatif.** Simpan galeri ke `ml/reports/qualitative/`: 5 contoh berhasil, 5 gagal, pasangan mirip (katsudon vs tendon, oyakodon vs katsudon, ramen vs udon), dan foto dengan pencahayaan buruk. Tiap contoh diberi catatan satu kalimat tentang penyebab gagal.

Tabel hasil yang akan diisi:

| Model | mAP@0.5 | mAP@0.5:0.95 | Recall MERAH | MERAH lolos | Akurasi status | ms/gambar |
| --- | --- | --- | --- | --- | --- | --- |
| YOLOv11s fine-tuned |  |  |  |  |  |  |
| YOLOv11s + eskalasi |  |  |  |  |  |  |
| Grounding DINO tiny (nama UEC) |  |  |  |  |  |  |
| Grounding DINO tiny (nama deskriptif) |  |  |  |  |  |  |

## Cara kerja dengan OpenCode

Pakai OpenCode untuk tugas kecil dengan target yang bisa dicek mesin (tes lulus, build sukses, skema JSON cocok). Hindari memberi satu perintah besar seperti "buatkan seluruh aplikasi". OpenCode punya dua agen utama bawaan: **Plan** (tidak mengedit file, untuk merancang) dan **Build** (akses penuh, untuk mengerjakan). Pindah antarkeduanya dengan **Shift+Tab atau /agents (OpenCode V2; di V1 tombolnya Tab)**.

Siklus per tugas:

1. **Plan**: jelaskan tugasnya, minta rencana file yang akan diubah + tes yang akan ditulis. Koreksi rencananya sebelum lanjut.
2. **Build**: minta kerjakan sesuai rencana, tulis tes dulu, lalu jalankan perintah cek dari `AGENTS.md` sampai lulus.
3. **Review**: panggil `@reviewer` untuk meninjau diff, terutama jalur yang bisa membuat hidangan MERAH tampil HIJAU.
4. **Anda cek sendiri** di browser, lalu commit. Satu tugas = satu commit, supaya mudah di-revert jika agen salah arah.

Aturan praktis:

- Ekspor dokumen ini ke Markdown dan simpan sebagai `docs/rencana.md`, karena `opencode.json` di atas memuatnya sebagai instruksi.
- Satu sesi OpenCode per fase. Di awal sesi, sebut fase dan file yang relevan dengan `@path/ke/file`.
- Isi `halal_kb.json` dan pilihan 24 kelas adalah keputusan domain: Anda yang memutuskan, agen hanya merapikan formatnya.
- Agen tidak bisa menjalankan training Colab. Jalankan sendiri, lalu tempel log/metriknya ke sesi jika butuh analisis.
- Jika agen berputar-putar pada error yang sama lebih dari 2 kali, hentikan, kembali ke Plan, dan minta ia menjelaskan penyebabnya dulu.

Contoh prompt per fase (sesuaikan):

```text
[Fase 0, Build]
Buat kerangka repo sesuai AGENTS.md dan docs/rencana.md bagian "Tech stack dan struktur repo".
web/: create-next-app TypeScript + Tailwind + App Router, tambah vitest, script typecheck.
ml/: requirements.txt (ultralytics, pycocotools, transformers, pandas, pytest), folder scripts/ kosong dengan docstring.
Selesai jika `npm run build` dan `python -m pytest -q` lulus.
```

```text
[Fase 1, Plan lalu Build]
Tulis ml/scripts/prepare_data.py sesuai langkah 1-8 di docs/rencana.md Fase 1.
Input: folder COCO hasil unzip hieupth/uec256_384. Output: format YOLO + splits/*.txt + configs/halallens.yaml + reports/data_stats.json.
Tulis pytest dengan fixture COCO mini (3 gambar, 1 gambar multi-hidangan duplikat) untuk menguji penggabungan dan konversi kotak.
```

```text
[Fase 3, Build]
Implementasikan web/lib/inference/postprocess.ts: input tensor [1,28,8400] + info letterbox, output daftar kotak di koordinat asli dengan NMS class-agnostic IoU 0.45.
Tulis tes dulu memakai web/tests/golden/*.json. Jangan ubah file golden.
```

```text
[Fase 3, Build]
Implementasikan web/lib/halal/status.ts: lookup halal_kb.json, aturan eskalasi MERAH (T_RED) dan tidak yakin (T_UNSURE) dari data/thresholds.json.
Tes wajib: kotak dengan kelas teratas HIJAU tetapi skor kelas MERAH >= T_RED harus berstatus KUNING dan escalated=true.
```

```text
[Fase 4, Build]
Tulis ml/scripts/eval_status.py: cocokkan GT dan prediksi (IoU>=0.5), hitung recall MERAH, MERAH lolos, akurasi status, matriks konfusi.
Pakai aturan status yang sama dengan web/lib/halal/status.ts. Tambahkan tes yang membandingkan keduanya pada 20 kasus sintetis.
```

## Jadwal, risiko, dan definition of done

Rencana ini mengasumsikan 6 minggu kerja untuk 2 orang; geser panjang tiap fase jika tenggat proyek berbeda. Jalur web dan jalur ML berjalan paralel, dan satu-satunya titik tunggu adalah `best.onnx` di akhir minggu ke-3.

&#91;embedded content: jadwal 6 minggu · fase per jalur dan titik gerbang\]

Selama minggu 2 dan 3, web dikembangkan dengan model dummy `yolo11n.onnx`; begitu `best.onnx` siap, model diganti dan golden test menjadi gerbang minggu ke-4.

### Risiko utama

| Risiko | Dampak | Mitigasi |
| --- | --- | --- |
| Hidangan mirip tertukar (katsudon vs tendon) | Hidangan berbabi tampil KUNING/HIJAU | Aturan eskalasi MERAH, laporkan matriks konfusi |
| Anotasi sedikit di beberapa kelas | AP kelas itu rendah | Cek `data_stats.json` sebelum training, ganti kelas jika perlu |
| Kuota GPU Colab habis | Training terputus | Simpan run ke Google Drive, lanjutkan dengan `resume=True` |
| Postprocess TS berbeda dari Python | Angka laporan tidak mencerminkan aplikasi | Golden test wajib lulus |
| Foto restoran nyata berbeda dari UECFOOD-256 | Akurasi di lapangan turun | Uji 20–30 foto sendiri, masukkan ke evaluasi kualitatif |
| Lisensi dataset research only | Tidak boleh dipakai komersial atau diunggah ulang | Jangan commit dataset, cantumkan sitasi Kawano & Yanai (2014) |
| Agen mengubah kode di luar tugas | Regresi diam-diam | Satu tugas satu commit, `@reviewer`, izin bash `ask` |

### Definition of done

- [ ] Split data bisa diulang: menjalankan `prepare_data.py` dua kali menghasilkan daftar file yang identik.
- [ ] Tabel hasil di Fase 4 terisi untuk YOLOv11 dan Grounding DINO pada test set yang sama.
- [ ] Recall MERAH dan MERAH lolos dilaporkan, dengan dan tanpa aturan eskalasi.
- [ ] `/api/detect` menolak file bukan gambar dan file > 10 MB.
- [ ] Golden test, unit test, lint, typecheck, dan build lulus.
- [ ] Web menampilkan kotak, nama, status, alasan, dan label "tidak yakin" di HP dan desktop.
- [ ] Halaman `/evaluasi` menampilkan perbandingan dan contoh kualitatif.
- [ ] Catatan "bukan sertifikasi halal" tampil di setiap hasil.

### Sumber

- [OpenCode: Agents](https://opencode.ai/docs/agents/)
- [OpenCode: Instructions (AGENTS.md)](https://opencode.ai/docs/rules/)
- [Ultralytics: ONNX export](https://docs.ultralytics.com/integrations/onnx/)
- [Hugging Face: hieupth/uec256\_384](https://huggingface.co/datasets/hieupth/uec256_384)
- [Versio.io: versi Next.js terbaru](https://www.versio.io/en/product-release-end-of-life-eol-vercel-nextjs.html)
