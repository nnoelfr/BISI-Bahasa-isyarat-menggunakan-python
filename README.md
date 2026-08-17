# Penerjemah Bahasa Isyarat Otomatis

Proyek ini mendeteksi gestur tangan lewat webcam, mengenalinya sebagai
huruf/kata bahasa isyarat, menampilkannya sebagai teks, dan bisa
mengucapkannya lewat suara (text-to-speech) untuk lawan bicara.

Cara kerja singkat: MediaPipe melacak 21 titik sendi tangan → titik-titik
itu dijadikan angka (fitur) → model machine learning (Random Forest)
mengklasifikasikan angka itu jadi label gestur yang kamu tentukan sendiri.

## 0. Yang perlu disiapkan
- Komputer dengan webcam (laptop bawaan sudah cukup).
- Python 3.9–3.11 terpasang (MediaPipe belum stabil di 3.12+, jadi hindari dulu).
- Ruangan dengan pencahayaan cukup terang dan latar belakang tidak terlalu ramai.

## 1. Install dependencies
Buka terminal di folder proyek ini, lalu jalankan:

```
python -m venv venv
```

Aktifkan virtual environment:
- Windows: `venv\Scripts\activate`
- macOS/Linux: `source venv/bin/activate`

Lalu install semua library:
```
pip install -r requirements.txt
```

## 2. Rekam data gestur (WAJIB, ini bagian terpenting)
Model tidak akan tahu gestur apa pun sebelum kamu mengajarinya. Untuk
setiap gestur/huruf/kata yang ingin dikenali, jalankan:

```
python collect_data.py --label A --jumlah 200
```

Ganti `A` dengan nama gestur (contoh: `B`, `HALO`, `TERIMA_KASIH`,
`YA`, `TIDAK`). Ulangi perintah ini satu per satu untuk **setiap** gestur.

Saat jendela kamera terbuka:
1. Posisikan tangan agar terlihat jelas.
2. Tekan **SPASI** untuk mulai merekam.
3. Selama merekam, gerakkan tangan sedikit-sedikit (ubah jarak ke kamera,
   sedikit miringkan) supaya data bervariasi — ini kunci mengurangi
   kegagalan deteksi nanti.
4. Tekan **SPASI** lagi untuk jeda, **ESC** untuk selesai lebih awal.

> Tips supaya sekali jadi dan minim gagal:
> - Rekam minimal 150–200 sampel per gestur.
> - Pastikan setiap gestur punya bentuk tangan yang cukup berbeda satu
>   sama lain (gestur yang mirip akan sering tertukar).
>   Sesi rekaman untuk label berbeda akan tersimpan bertumpuk di file
>   `data/dataset.csv`, jadi kamu bisa mengulang kapan saja untuk menambah data.

## 3. Latih model
Setelah semua gestur direkam:

```
python train_model.py
```

Script ini akan menampilkan laporan akurasi per label. Kalau ada label
dengan akurasi rendah, itu tandanya perlu rekam data tambahan untuk
label tersebut (ulangi langkah 2 lalu latih ulang).

## 4. Jalankan penerjemah
```
python translate.py
```

- Teks hasil deteksi tampil di layar secara real-time.
- Saat sebuah gestur bertahan stabil selama ~0.8 detik, otomatis
  ditambahkan ke kalimat.
- Tekan **SPASI** untuk mengucapkan kalimat yang tersusun lewat speaker
  (berguna untuk berbicara ke lawan bicara yang tidak paham isyarat).
- Tekan **c** untuk menghapus kalimat, **ESC** untuk keluar.

## Struktur folder
```
sign-translator/
├── requirements.txt
├── collect_data.py     # langkah 1: rekam data
├── train_model.py      # langkah 2: latih model
├── translate.py         # langkah 3: jalankan penerjemah
├── data/
│   └── dataset.csv     # terbentuk otomatis saat rekam data
└── model/
    ├── gesture_model.joblib   # terbentuk otomatis setelah training
    └── labels.joblib
```

## Mengapa desain ini meminimalkan kegagalan
- **Normalisasi terhadap pergelangan tangan**: posisi tangan di frame
  tidak memengaruhi hasil, hanya bentuknya — jadi tidak perlu tangan
  selalu di titik yang sama.
- **Ambang kepercayaan (`CONFIDENCE_THRESHOLD`)**: prediksi dengan
  keyakinan rendah ditandai `?` alih-alih dipaksa jadi salah satu label,
  supaya tidak menghasilkan teks yang salah.
- **Stabilisasi waktu (`STABLE_SECONDS`)**: gestur harus bertahan dulu
  sebelum masuk ke kalimat, supaya gerakan transisi antar-gestur tidak
  ikut terekam sebagai huruf yang salah.
- **Random Forest**: cukup akurat untuk data landmark tangan berdimensi
  kecil (63 angka), cepat dilatih, dan tidak butuh GPU.

## Kalau ingin dikembangkan lebih lanjut
- Tambah dukungan dua tangan sekaligus (`max_num_hands=2`) untuk isyarat
  yang memakai kedua tangan.
- Ganti Random Forest dengan model urutan (LSTM/Transformer kecil) kalau
  ingin mengenali isyarat berbasis gerakan (bukan cuma bentuk statis),
  misalnya untuk kata-kata dalam BISINDO yang melibatkan gerakan tangan.
- Tambahkan mode "koreksi": jika prediksi salah, kamu bisa menekan tombol
  untuk memperbaiki teks sebelum diucapkan.
