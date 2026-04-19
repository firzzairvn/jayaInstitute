# Proyek Akhir: Menyelesaikan Permasalahan Jaya Jaya Institue

## Business Understanding

Jaya Jaya Institut merupakan salah satu institusi pendidikan perguruan tinggi yang telah berdiri sejak tahun 2000. Hingga saat ini, institusi ini telah mencetak banyak lulusan dengan reputasi yang sangat baik. Akan tetapi, terdapat banyak juga siswa yang tidak menyelesaikan pendidikannya alias _dropout_.

## Permasalahan Bisnis

Berdasarkan dataset yang tersedia, _data scientist_ diminta untuk melakukan analisis mendalam guna mencari faktor-faktor krusial apa saja yang mempengaruhi tingginya angka _dropout_ pada mahasiswa di Jaya Jaya Institut.

## Cakupan Proyek

1. **Analisis Dataset:** Mengolah dataset `Predict Students' Dropout and Academic Success` dengan total **4.424 baris data**, berfokus pada fitur target yaitu **Status**.
2. **Eksplorasi Data Menyeluruh:** Menggunakan seluruh data yang tersedia guna mendapatkan _insight_ yang maksimal mengingat jumlah baris data yang cukup terbatas.
3. **Pemodelan Prediktif:** Membangun model _Machine Learning_ menggunakan algoritma **Random Forest Classifier** untuk memprediksi probabilitas status mahasiswa (**Graduate** atau **Dropout**).

## Persiapan

**Sumber data:** [Predict Students' Dropout and Academic Success (UCI Machine Learning Repository)](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)

### 1. Persiapan Environment (Virtual Environment)

**Pengguna Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**Pengguna macOS/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Instalasi Dependensi

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib sqlalchemy
```

_(atau `pip install -r requirements.txt` )_

### 3. Business Dashboard

Dashboard yang dikembangkan menyajikan insight strategis dari data yang telah dibersihkan. Proses pembersihan data (seperti penanganan anomali format nilai) terdokumentasi lengkap di dalam `notebook.ipynb`.
Poin Utama Dashboard:

- Metrik Umum: Total Mahasiswa, Nilai Masuk (Terendah, Tertinggi, Rata-rata).
- Tingkat Dropout Institut: Berada di angka 32,12%.
- Area Berisiko Tinggi: Jurusan Management (evening) mencatatkan angka dropout tertinggi (136 mahasiswa).
- Indikator Finansial: Masalah hutang menjadi faktor dominan, di mana 62% dari total mahasiswa yang dropout tercatat memiliki tunggakan/hutang.

### 4. Menjalankan Sistem Dashboard Metabase dan Machine Learning

**Untuk menjalankan Dashboard Metabase lakukan cara berikut:**

1. Tarik image Metabase versi v0.46.4

```bash
docker pull metabase/metabase:v0.46.4
```

2. Jalankan container Metabase:

```bash
docker run -p 3000:3000 --name institute --network=pg-network metabase/metabase
```

3. Salin database Metabase yang telah dikonfigurasi

```bash
docker cp institute:/metabase.db/metabase.db.mv.db ./
```

4. Restart container dan akses via http://localhost:3000.
   **Kredensial Login:**

- Email: `root@mail.com` | Password: `root123`

**Untuk menjalankan sistem prediksi berbasis antarmuka Streamlit, gunakan langkah berikut:**

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

### 5. Conclusion

Berdasarkan hasil analisis data dan pemodelan, didapatkan beberapa kesimpulan utama:

**Data Conclusion**

1. **Tingkat Risiko**: Angka dropout sebesar 32,12% menunjukkan perlunya perhatian khusus pada retensi mahasiswa.

2. **Demografi & Gender**: Mahasiswa laki-laki memiliki risiko dropout lebih tinggi (56,1%) dibandingkan perempuan (30,2%).

3. **Kekuatan Finansial**: Beasiswa terbukti menjadi faktor pendukung kelulusan yang kuat (tingkat kelulusan penerima beasiswa mencapai 86,1%). Sebaliknya, mahasiswa dengan status Debtor (memiliki hutang) memiliki tingkat dropout sangat kritis, yakni 75,5%.

4. **Indikator Akademik**: Mahasiswa yang lulus cenderung memiliki performa yang stabil. Penurunan nilai yang signifikan dari semester 1 ke semester 2 merupakan sinyal kuat mahasiswa akan melakukan dropout.

**Machine Learning Conclusion**

1. Algoritma: Penggunaan `RandomForestClassifier` sangat efektif karena sifatnya yang robust terhadap outlier, sehingga data ekstrem tetap memberikan informasi tanpa merusak akurasi model.
2. Kinerja Model: Model mencapai rata-rata F1-Score **91%**.

- Dropout: Precision **95%**, Recall **89%**.
- Graduate: Precision **89%**, Recall **98%**.

**Link Prototype:** [Prototype Model Machine Learning Jaya Institute](https://jayainstitute-gpta5wjsmywtd25mjsbcpq.streamlit.app/)

### 6. Rekomendasi Action Items

Guna menekan angka dropout, institusi disarankan melakukan langkah berikut:

1. **Optimalisasi Bantuan Finansial**: Memperluas jangkauan beasiswa atau skema bantuan dana bagi mahasiswa yang teridentifikasi sebagai Debtor.
2. **Intervensi Akademik Dini**: Membangun sistem peringatan dini yang memantau penurunan nilai dari semester 1 ke semester 2.
3. **Review Jurusan Management**: Melakukan audit kurikulum dan metode pengajaran pada jurusan Management (evening) untuk memastikan beban studi sesuai dengan profil mahasiswa.
