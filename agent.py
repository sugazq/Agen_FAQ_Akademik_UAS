"""Agen FAQ Akademik Agentic Campus - Sentence-BERT Bahasa Indonesia.

Siklus agen: Sense (terima pertanyaan) -> Reason (embedding + cosine similarity)
-> Act (jawab / minta klarifikasi / tolak di luar cakupan).
"""
import json, re, os
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "firqaaa/indo-sentence-bert-base"
HERE = os.path.dirname(os.path.abspath(__file__))
TAU = 0.472      # ambang jawab (hasil kalibrasi pada notebook UTS)
TAU_LOW = 0.415  # di bawah ini pasti luar cakupan; antara TAU_LOW dan TAU -> minta konfirmasi
MARGIN = 0.03    # selisih minimum top-1 dan top-2 agar tidak dianggap ambigu

KATA_DOMAIN = ["rusak", "kerusakan", "melaporkan", "laporan", "hilang", "kehilangan", "bayar", "membayar",
               "lunas", "jadwal", "bentrok", "nilai", "mahasiswa", "dosen", "skripsi", "praktikum", "proyektor",
               "akademik", "kampus", "internet", "perpustakaan", "laboratorium", "legalisir", "melegalisir",
               "ijazah", "transkrip", "semester", "cuti", "beasiswa", "fasilitas", "keamanan", "pembayaran"]


class AgenFAQ:
    def __init__(self, faq_path=None, tau=TAU, margin=MARGIN, tau_low=TAU_LOW, device=None):
        self.tau, self.margin, self.tau_low = tau, margin, tau_low
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME).to(self.device).eval()
        with open(faq_path or os.path.join(HERE, "faq.json"), encoding="utf-8") as f:
            self.faq = json.load(f)
        self.ids = [x["id"] for x in self.faq]
        self.faq_emb = self.encode([x["pertanyaan"] for x in self.faq])
        self._bangun_kamus()

    # ---------- Koreksi typo (jarak edit 1) ----------
    def _bangun_kamus(self):
        """Kamus kata = kosakata tokenizer (kata utuh) + kata dari FAQ. Peringkat kecil = diprioritaskan."""
        self.kamus = {}
        for w, i in self.tokenizer.get_vocab().items():
            if re.fullmatch(r"[a-z]{4,}", w):              # kata < 4 huruf tidak dipakai sebagai target koreksi
                self.kamus[w] = i + 1                      # id kecil ~ kata lebih sering muncul
        for x in self.faq:
            for w in re.findall(r"[a-z]{4,}", (x["pertanyaan"] + " " + x["jawaban"]).lower()):
                self.kamus[w] = 0                          # kata domain FAQ diprioritaskan
        for w in KATA_DOMAIN:
            self.kamus[w] = 0

    @staticmethod
    def _edit1(w):
        abc = "abcdefghijklmnopqrstuvwxyz"
        sp = [(w[:i], w[i:]) for i in range(len(w) + 1)]
        hapus = [a + b[1:] for a, b in sp if b]
        tukar = [a + b[1] + b[0] + b[2:] for a, b in sp if len(b) > 1]
        ganti = [a + c + b[1:] for a, b in sp if b for c in abc]
        sisip = [a + c + b for a, b in sp for c in abc]
        return set(hapus + tukar + ganti + sisip)

    def koreksi(self, teks, min_panjang=4):
        """Perbaiki kata yang salah ketik 1 huruf. Kembalikan (teks_baru, [(asal, hasil), ...])."""
        perubahan = []
        def ganti(m):
            kata = m.group(0)
            k = kata.lower()
            if len(k) < min_panjang or k in self.kamus:
                return kata                                 # kata benar / pendek / singkatan: biarkan
            kandidat = [c for c in self._edit1(k) if c in self.kamus]
            if not kandidat:
                return kata
            terbaik = min(kandidat, key=lambda c: self.kamus[c])
            perubahan.append((kata, terbaik))
            return terbaik
        return re.sub(r"[A-Za-z]+", ganti, teks), perubahan

    @torch.no_grad()
    def encode(self, texts, batch_size=16, max_length=64):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for i in range(0, len(texts), batch_size):
            b = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                               max_length=max_length, return_tensors="pt").to(self.device)
            last = self.model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            v = (last * m).sum(1) / m.sum(1).clamp(min=1e-9)          # mean pooling
            out.append(torch.nn.functional.normalize(v, p=2, dim=1).cpu().numpy())
        return np.vstack(out)

    def skor(self, pertanyaan_list):
        return self.encode(pertanyaan_list) @ self.faq_emb.T         # cosine similarity

    def jawab(self, pertanyaan, top_k=3):
        h = {"input": pertanyaan, "status": None, "faq": None, "skor": None,
             "kandidat": [], "jawaban": "", "pesan": "", "koreksi": []}
        if not isinstance(pertanyaan, str) or not pertanyaan.strip():
            h.update(status="kosong", pesan="Pertanyaan kosong. Silakan tulis pertanyaan Anda.")
            return h
        if len(re.findall(r"[A-Za-z]{2,}", pertanyaan)) < 2:
            h.update(status="terlalu_pendek", pesan="Pertanyaan terlalu singkat. Mohon jelaskan lebih rinci.")
            return h
        teks, h["koreksi"] = self.koreksi(pertanyaan)       # perbaiki typo sebelum embedding
        h["input_terkoreksi"] = teks
        sims = self.skor([teks])[0]
        urut = np.argsort(sims)[::-1][:top_k]
        h["kandidat"] = [{"id": self.ids[j], "pertanyaan": self.faq[j]["pertanyaan"],
                          "skor": round(float(sims[j]), 3)} for j in urut]
        s1, s2 = float(sims[urut[0]]), float(sims[urut[1]])
        h["skor"] = round(s1, 3)
        j = int(urut[0])
        if s1 < self.tau_low:
            h.update(status="luar_cakupan",
                     pesan="Pertanyaan ini tampaknya di luar cakupan FAQ agen. Silakan hubungi layanan informasi kampus.")
        elif s1 < self.tau:
            h.update(status="konfirmasi", faq=self.ids[j], jawaban=self.faq[j]["jawaban"],
                     pesan=f'Kemiripan agak rendah. Mungkin maksud Anda: "{self.faq[j]["pertanyaan"]}"')
        elif (s1 - s2) < self.margin:
            h.update(status="ambigu",
                     pesan=f"Pertanyaan bisa terkait '{self.ids[urut[0]]}' atau '{self.ids[urut[1]]}'. Mohon perjelas.")
        else:
            h.update(status="ok", faq=self.ids[j], jawaban=self.faq[j]["jawaban"],
                     pesan=f'Pertanyaan paling mirip dengan FAQ: "{self.faq[j]["pertanyaan"]}"')
        return h
