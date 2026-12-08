# HalalLens-JP

Deteksi hidangan Jepang (YOLOv11, 24 kelas UECFOOD-256) + status halal MERAH/KUNING/HIJAU dari basis pengetahuan.

## Struktur
- web/  Next.js 16 App Router (TypeScript). Inferensi ONNX di app/api/detect/route.ts (runtime nodejs).
- ml/   Python 3.11 + ultralytics. Data, training, ekspor, evaluasi.
- data/ classes.json dan halal_kb.json = SATU-SATUNYA sumber kelas & status. Dipakai web dan ml.
- docs/rencana.md = rencana arsitektur & fase proyek (baca saat merencanakan fase baru).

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