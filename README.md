# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding

aya Jaya Institut merupakan salah satu institusi pendidikan perguruan yang telah berdiri sejak tahun 2000. Hingga saat ini ia telah mencetak banyak lulusan dengan reputasi yang sangat baik. Akan tetapi, terdapat banyak juga siswa yang tidak menyelesaikan pendidikannya alias dropout.

### Permasalahan Bisnis

Berdasarkan dataset tersebut data scientist diminta untuk mencari faktor apa saja yang mempengaruhi tingginya dropout.

### Cakupan Proyek

1. Menganalisis dataset `Predict Students' Dropout and Academic Success` dengan total row (4,424 baris data) dengan fitur target prediksi yaitu _Status_.
2. Dikarenakan total data yang digunakan cukup minim. Pada proyek kali ini saya menggunakan seluruh data yang dapat digunakan untuk mendapatkan sebanyak mungkin insight dari data tersebut.
3. Membangun model _Machine Learning_ menggunakan _Random Forest Classifier_ untuk memprediksi status mahasiswa _Graduate_ / _Enrolled_ / _Dropout_

### Persiapan

Sumber data: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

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

## Business Dashboard

Dashboard yang dikembangkan berisikan insight dari data yang tersedia. Sebelum data ditampilkan didalam dashboard, data perlu untuk diperbaiki yang detail perbaikannya ada di `notebook.ipynb`. Hal yang perlu ditampilkan pada dashboard yaitu Insight general seperti `Total Mahasiswa`, `Nilai Masuk Terendah`, `Nilai Masuk Tertinggi` maupun `Nilai Masuk rata-rata`. Lalu berdasarkan ketersediaan data, dapat diketahui bahwa jurusan `Management (evening)` memiliki tingkat dropout tertinggi sebanyak _136_ total data. Lalu secara keseluruhan tingkat dropout dari Jaya Institute sebesar _32.12%_. Faktor risiko hutang ternyata berdampak besar kepada tingginya tingkat `Dropout` sebesar _62%_ mahasiswa yang melakukan _dropout_ dikarenakan memiliki hutang.

## Menjalankan Sistem Machine Learning

Untuk menjalankan sistem prediksi yang menggunakan streamlit gunakan kode berikut di terminal untuk menginstall library terlebih dahulu dan menjalankan programnya.

```
1. pip install -r requirements.txt
2. streamlit run dashboard.py
```

Buka browser dan akses Metabase melalui: http://localhost:3000
**Akun Metabase**

Email: root@mail.com

Password: root123

## Conclusion
Berdasarkan insight dari data yang tersedia terdapat beberapa konklusi yang bisa dijelaskan untuk mengatasi tingginya tingkat dropout.
### Data Conclusion
1. Berdasarkan data tersebut diketahui meskipun tingkat _graduate_ mahasiswa cukup tinggi, namun tingkat _dropout_ mahasiswa juga bisa dikatakan tinggi tercermin bahwa tingkat _dropout_ sebesar **32,12%**.
2. Berdasarkan gender mahasiswa berjenis kelamin laki-laki (Male) ternyata memiliki tingkat persentase dropout yang lebih besar (56.1%) dibandingkan dengan mahasiswa perempuan yang persentase lulusnya jauh lebih baik (69.7%). 
3. Mahasiswa penerima beasiswa memiliki tingkat kelulusan hingga **86.1%**, sedangkan yang tidak menerima beasiswa peluang dropout-nya hampir mencapai separuhnya (48.3%). Dari data tersebut dapat disimpulkan bahwa penerima beasiswa memiliki tingkat kelulusan tinggi yang karena terbantu dari faktor ekonomi.
4. Mahasiswa yang tercatat memiliki hutang (Debtor = 1) memiliki tingkat dropout yang sangat tinggi (mencapai 75.5%). Sebaliknya, mahasiswa tanpa hutang lebih banyak yang berhasil lulus (65.5%).
5. Mahasiswa yang Lulus (Graduate) memiliki distribusi Delta Grade yang terpusat erat di angka 0, artinya performa mereka sangat stabil dan konsisten dari semester 1 ke semester 2
Sebaliknya, mahasiswa yang Dropout menunjukkan penyebaran distribusi yang lebih melebar ke arah negatif, yang berarti sebelum mereka dropout, performa/nilai mereka mengalami penurunan yang signifikan di semester kedua.

### Machine Learning conclusion
1. Model machine learning yang digunakan adalah model `RandomForestClassifier`, model ini bisa dikatakan kebal terhadap robust maka dari itu selain tidak diperlukannya penghapusan outlier model ini juga tidak peduli seberapa jauh nilai ekstrem tersebut berada, sehingga outlier tidak akan merusak performa model.
2. Berdasarkan data evaluasi yang dilakukan dapat diketahui bahwa model memiliki akurasi f1-score sebesar **91%** dengan rincian sebagai berikut :
**Dropout**
```bash
precision: 95% 
recall: 89%
f1-score: 88%
```
**Graduate**
```bash
precision: 89%
recall: 98%
f1-score: 93%
```
3. Untuk machine learning hanya menggunakan 2 label data yaitu `Graduate` dan `Dropout`
### Rekomendasi Action Items

Berikan beberapa rekomendasi action items yang harus dilakukan perusahaan guna menyelesaikan permasalahan atau mencapai target mereka.

- Untuk meningkatkan persentase kelulusan pada yang ada pada mahasiswa, institute dapat untuk memberikan fasilitas beasiswa lebih banyak untuk mahasiswa yang membutuhkan berdasarkan background pendidikan dan pekerjaan dari orang tua serta GDP mereka.
- Memperbaiki modul pelajaran pada jurusan **Management** yang mungkin pada jurusan tersebut tingkat kompleksitas materi yang tinggi namun tidak dibarengi dengan pengajar maupun modul pelajaran yang dapat meningkatkan pemahaman mahasiswa terhadap mata kuliahnya.
