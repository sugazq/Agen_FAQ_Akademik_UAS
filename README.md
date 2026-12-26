# Agen FAQ Akademik — Agentic Campus

NLP Agent berbahasa Indonesia yang menjawab pertanyaan akademik mahasiswa (KRS, nilai, cuti, UKT, Wi-Fi, perpustakaan, dan lainnya) dengan mencari FAQ yang **maknanya** paling mirip, bukan sekadar kata yang sama. Dibuat sebagai tugas UAS mata kuliah NLP (CPMK 05.02).

**Penulis:** Agus Rizky Ramdhani · NIM 1237050033 · Kelas IF A

## Fitur

- **Pencarian semantik** memakai Sentence-BERT Bahasa Indonesia (pre-trained, tanpa fine-tuning).
- **Keputusan agen (Sense → Reason → Act):** menjawab, meminta klarifikasi, memberi jawaban tentatif ("mungkin maksud Anda"), atau menolak karena di luar cakupan.
- **Toleransi salah ketik 1 huruf**, dengan koreksi yang ditampilkan ke pengguna.
- **Antarmuka web** bergaya chat: badge status, skor kemiripan, kandidat FAQ teratas, dan daftar cakupan FAQ.
- **API JSON** (`POST /api/tanya`) agar mudah dihubungkan ke aplikasi lain.
- **Mode demo offline** pada halaman web (pencocokan n-gram karakter, tanpa model) bila server tidak aktif.

## Cara kerja

```
Pertanyaan ─► Koreksi typo ─► Tokenisasi WordPiece ─► Transformer encoder (12 layer)
          ─► Mean pooling ─► Vektor 768-d ─► Cosine similarity ke 12 FAQ
          ─► Keputusan ─► Jawaban di web
```

| Kondisi skor teratas (s1) | Status | Tindakan agen |
|---|---|---|
| s1 < `TAU_LOW` | `luar_cakupan` | Menolak dan mengarahkan ke layanan informasi kampus |
| `TAU_LOW` ≤ s1 < `TAU` | `konfirmasi` | Menampilkan FAQ terdekat sebagai "mungkin maksud Anda" |
| s1 ≥ `TAU` dan selisih dengan kandidat kedua < `MARGIN` | `ambigu` | Meminta pertanyaan diperjelas |
| s1 ≥ `TAU` dan selisih cukup besar | `ok` | Menjawab dengan FAQ teratas |

Input kosong (`kosong`) dan terlalu singkat (`terlalu_pendek`) ditangani sebelum pencarian. Nilai bawaan: `TAU = 0.472`, `TAU_LOW = 0.415`, `MARGIN = 0.03`. Di notebook, TAU dan TAU_LOW dikalibrasi ulang pada set kalibrasi.

## Struktur proyek

| Berkas | Fungsi |
|---|---|
| `Asesmen_CPMK0502_UAS.ipynb` | Notebook UAS: penulisan berkas, kalibrasi, evaluasi, demo, dan web |
| `agent.py` | Kelas `AgenFAQ` (inti NLP Agent) |
| `app.py` | Server Flask dan endpoint `/api/tanya` |
| `web/index.html` | Antarmuka web |
| `faq.json` | Basis pengetahuan 12 FAQ |
| `requirements.txt` | Dependensi Python |

## Menjalankan

### Lokal

```bash
pip install -r requirements.txt
python app.py
```

Tunggu sampai muncul tulisan `Running on ...`, lalu buka http://localhost:5000. Saat pertama kali, model (sekitar 500 MB) diunduh dari Hugging Face, jadi perlu internet.

### Google Colab

1. Unggah dan buka `Asesmen_CPMK0502_UAS.ipynb`.
2. Jalankan sel dari atas sampai bagian 6A (server).
3. Jalankan **6B** untuk tampilan di dalam Colab, atau **6C** untuk link publik `trycloudflare.com` yang dibuka layar penuh.

Jangan membuka `localhost` dari Colab: alamat itu menunjuk ke komputer Anda, bukan ke Colab.

## Contoh API

```bash
curl -X POST http://localhost:5000/api/tanya \
  -H "Content-Type: application/json" \
  -d '{"pertanyaan": "bagaimna cara melaperkan ac rsak"}'
```

Respons (ringkas):

```json
{
  "status": "ok | konfirmasi | ambigu | luar_cakupan | terlalu_pendek | kosong",
  "skor": 0.0,
  "faq": "id FAQ terpilih atau null",
  "jawaban": "teks jawaban",
  "pesan": "penjelasan keputusan agen",
  "koreksi": [["kata asli", "kata terkoreksi"]],
  "input_terkoreksi": "teks setelah koreksi",
  "kandidat": [{"id": "...", "pertanyaan": "...", "skor": 0.0}]
}
```

## Evaluasi

Pada eksperimen UTS (set uji 16 kalimat): 10 dari 12 pertanyaan dalam cakupan dijawab dengan FAQ yang benar, dan 3 dari 4 pertanyaan luar cakupan ditolak. Akurasi top-1 TF-IDF 0,833 dibanding 0,917 untuk Sentence-BERT. Set uji sangat kecil, sehingga angka ini indikatif dan selisihnya tidak bermakna secara statistik. Jalankan sel evaluasi di notebook untuk angka versi terbaru (termasuk `TAU_LOW` dan koreksi typo).

## Keterbatasan

- Hanya 12 FAQ dengan jawaban generik; belum terhubung ke data resmi kampus.
- Koreksi typo hanya untuk salah 1 huruf, dan pilihan kata bisa keliru bila ada beberapa kandidat.
- Zona `konfirmasi` dapat memberi jawaban tentatif untuk pertanyaan luar cakupan yang skornya kebetulan tinggi.
- Tanpa fine-tuning, beberapa pertanyaan dengan makna berdekatan bisa tertukar.
- Agen belum punya memori percakapan.

## Pengembangan lanjutan

Menambah FAQ dan variasi pertanyaan, fine-tuning dengan data nyata, evaluasi pada set uji lebih besar, memori percakapan, dan integrasi dengan portal akademik.

## Kredit

Model: [`firqaaa/indo-sentence-bert-base`](https://huggingface.co/firqaaa/indo-sentence-bert-base) oleh Firqa Arasyi (2022), indo-sentence-bert: Sentence Transformer for Bahasa Indonesia with Multiple Negative Ranking Loss. Mengikuti lisensi model aslinya.
