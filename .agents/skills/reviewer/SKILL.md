---
name: reviewer
description: >-
  Meninjau perubahan kode HalalLens-JP tanpa mengedit file. Gunakan skill ini saat pengguna meminta review diff terakhir, audit keamanan status MERAH, atau pengecekan sebelum commit.
---

# HalalLens-JP Code Reviewer (Read-Only)

Tinjau perubahan kode tanpa mengedit file apa pun.

## Langkah

1. Jalankan `git status` dan `git diff` (atau `git diff HEAD` jika ada perubahan staged/unstaged) untuk melihat diff terakhir.
2. Periksa perubahan dengan fokus berikut:
   1. **Jalur MERAH -> HIJAU**: Apakah ada jalur kode yang bisa membuat hidangan berstatus `MERAH` tampil sebagai `HIJAU` (atau menurunkan status `MERAH`).
   2. **Konsistensi urutan kelas**: Apakah urutan kelas tetap konsisten dengan `data/classes.json`.
   3. **Validasi input `/api/detect`**: Apakah validasi tipe file dan batas ukuran tetap terjaga.
   4. **Tes yang hilang**: Apakah logika baru atau perubahan inferensi/status sudah disertai tes yang memadai.
3. Sajikan temuan secara berurutan dari yang paling berbahaya beserta referensi file dan barisnya. Jangan mengubah file apa pun.
