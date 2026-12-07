# Proyek 2 -- Pengukuran Subjek dan Objek dengan Stereo Camera

Mata kuliah: Pengolahan Citra dan Video\
Nama: Alvis Shohan Fawwaz Nizar\
NRP: 5024241019

**Video demo:** \[Tambahkan tautan YouTube atau Google Drive\]

## 1. Setup

-   **Kamera:** Dua webcam (index 3 dan 4), resolusi 640 × 480, dipasang
    pada satu penyangga.
-   **Baseline:** 10,59 cm.
-   **Chessboard:** 9 × 6 sudut dalam (10 × 7 kotak). Ukuran kotak yang
    digunakan adalah 2,41 cm berdasarkan pengukuran ulang dengan
    penggaris.
-   **Library:** OpenCV dan NumPy.
-   **Subjek:** Tinggi badan sebenarnya 171 cm.
-   **Objek:** Botol dengan tinggi sebenarnya 32 cm dan lebar 9,0 cm.

## 2. Menjalankan Program

Pasang library yang dibutuhkan:

``` bash
pip install -r requirements.txt
```

Jalankan program sesuai urutan berikut:

``` bash
python 01_capture_chessboard.py --left 4 --right 3 --cols 9 --rows 6 --backend dshow
python 02_calibrate.py --cols 9 --rows 6 --square 2.41
python 03_record_video.py --left 4 --right 3 --backend dshow --out video_stereo.avi
python 04_measure.py --video video_stereo.avi --calib stereo_calibration.yaml --single-z 265 --allow-cut
python 04_measure.py --video video_stereo.avi --calib stereo_calibration.yaml --bench
python 05_evaluate.py ground_truth.json results.csv
```

Sesuaikan indeks kamera dan tambahkan opsi `--swap` jika urutan kamera
kiri dan kanan berbeda. Hasil kalibrasi disimpan dalam
`stereo_calibration.yaml`.

### Tombol pada program pengukuran

  -----------------------------------------------------------------------
  Tombol                              Fungsi
  ----------------------------------- -----------------------------------
  `A`                                 Mengukur tinggi badan secara
                                      otomatis

  `1`                                 Mengukur tinggi badan secara manual
                                      dengan memilih titik kepala dan
                                      kaki

  `2`                                 Mengukur panjang objek

  `3`                                 Mengukur lebar atau lebar objek

  `4`                                 Mengukur tinggi objek

  `5`                                 Mengukur jarak dari satu titik

  `D`                                 Menampilkan disparity

  `E`                                 Menampilkan garis epipolar

  `X`                                 Membatalkan hasil pengukuran
                                      terakhir

  `S`                                 Mengambil screenshot
  -----------------------------------------------------------------------

## 3. Kalibrasi Kamera

Kalibrasi dilakukan pada masing-masing kamera, kemudian dilanjutkan
dengan kalibrasi stereo menggunakan `cv2.calibrateCamera` dan
`cv2.stereoCalibrate`. Proses ini menggunakan 26 pasangan gambar
chessboard dengan posisi, sudut, dan jarak yang bervariasi.

  Parameter                                  Hasil
  ------------------------------------ -----------
  Jumlah pasangan gambar                        26
  RMS kamera kiri                         0,182 px
  RMS kamera kanan                        0,170 px
  RMS stereo                              0,288 px
  Baseline                                10,59 cm
  Focal length setelah rectification     605,85 px

Vektor translasi hasil kalibrasi adalah `T = [−10,58; −0,07; −0,44]`.

## 4. Rectification

Rectification dilakukan menggunakan `cv2.stereoRectify` dan
`cv2.initUndistortRectifyMap`. Proses ini menyelaraskan kedua gambar
agar titik yang sama pada kamera kiri dan kanan berada pada baris yang
sama.

![Hasil rectification](rectification_demo.png)

Garis hijau pada gambar menunjukkan posisi baris yang sama sebelum dan
sesudah rectification. Dari titik-titik chessboard yang diuji, selisih
baris antara gambar kiri dan kanan setelah rectification memiliki
rata-rata 0,26 px dan maksimum 0,65 px.

## 5. Disparity dan Pengukuran Jarak

Peta disparity dibuat menggunakan metode `StereoSGBM`. Untuk mencari
disparity pada titik yang dipilih, program menggunakan template matching
pada baris yang sama, kemudian memperhalus posisi hingga tingkat
subpiksel.

Jarak dihitung menggunakan persamaan:

\[ Z = `\frac{f \cdot B}{d}`{=tex} \]

dengan (Z) adalah jarak objek dari kamera, (f) adalah focal length, (B)
adalah baseline, dan (d) adalah disparity. Koordinat 3D diperoleh
menggunakan matriks `Q` dari proses `stereoRectify`, dengan satuan
sentimeter.

### Pengujian jarak subjek

Pengukuran jarak dilakukan pada tujuh frame ketika subjek berdiri pada
jarak sebenarnya 265 cm dari kamera.

            Frame   Hasil pengukuran (cm)
  --------------- -----------------------
               24                  263,36
               75                  264,40
              110                  267,30
              271                  264,08
              372                  265,10
              454                  267,75
              542                  262,72
    **Rata-rata**              **264,96**

Rata-rata hasil pengukuran adalah 264,96 cm, dengan standar deviasi 1,91
cm. Selisihnya hanya 0,04 cm dari jarak sebenarnya, yaitu 265 cm. Hasil
ini menunjukkan bahwa sistem stereo dapat memperkirakan jarak subjek
dengan cukup akurat pada pengujian tersebut.

## 6. Metode Pengukuran

Ukuran objek dihitung dari jarak Euclidean antara dua titik dalam
koordinat 3D.

-   **Tinggi badan otomatis (`A`):** Program memisahkan subjek dari
    latar belakang berdasarkan disparity. Histogram disparity digunakan
    untuk mencari objek terdekat dengan ukuran yang cukup besar. Bagian
    lantai dipangkas, sedangkan area kepala dan rambut diperbaiki
    menggunakan GrabCut.
-   **Tinggi badan manual (`1`):** Pengguna memilih titik kepala dan
    kaki pada gambar.
-   **Tinggi dan lebar botol (`4` dan `3`):** Pengguna memilih dua
    titik pada objek untuk menentukan ukurannya.

Karena botol berbentuk silinder, ukuran kedalamannya dianggap sama
dengan lebarnya. Oleh karena itu, tidak ada pengukuran panjang yang
terpisah.

## 7. Pengujian FPS

Pengujian FPS dilakukan pada 1.639 frame dengan resolusi 640 × 480 untuk
setiap kamera.

  Pipeline                                               FPS   Waktu per frame
  ------------------------------------------------ --------- -----------------
  Stereo (rectification dua gambar + StereoSGBM)        41,6           24,1 ms
  Single camera (undistort satu kamera)              1.143,1            0,9 ms

Pengujian dijalankan menggunakan perintah:

``` bash
python 04_measure.py --video video_stereo.avi --calib stereo_calibration.yaml --bench
```

Spesifikasi perangkat: CPU ....

Pipeline stereo membutuhkan waktu lebih lama karena memproses dua gambar
dan menghitung disparity menggunakan StereoSGBM. Meskipun demikian,
hasil 41,6 FPS masih mencukupi untuk pemrosesan video sekitar 20--30
FPS. Single camera memiliki FPS lebih tinggi karena hanya melakukan
undistort pada satu gambar. Hasil benchmark ini tidak menghitung waktu
untuk membaca video dan menampilkan jendela program.

## 8. Evaluasi Hasil Pengukuran

Ukuran sebenarnya diperoleh menggunakan meteran dan penggaris: tinggi
badan 171 cm, tinggi botol 32 cm, lebar botol 9,0 cm, serta jarak
subjek ke kamera 265 cm.

Tabel berikut merangkum hasil pengukuran dari `results.csv`. Nilai
ditulis dalam bentuk rata-rata ± standar deviasi.

  ------------------------------------------------------------------------
  Pengukuran      Jumlah data         Ukuran   Hasil stereo          Error
                                  sebenarnya           (cm) 
                                        (cm)                
  ------------ -------------- -------------- -------------- --------------
  Jarak subjek              7          265,0  264,96 ± 1,91          0,02%

  Tinggi badan              8          171,0  171,50 ± 1,49          0,29%
  manual                                                    

  Tinggi badan              2          171,0  171,12 ± 2,89          0,07%
  otomatis                                                  

  Tinggi badan             17          171,0  175,24 ± 1,87          2,48%
  otomatis                                                  
  (kaki                                                     
  terpotong)                                                

  Tinggi botol             12           32,0   31,54 ± 1,04          1,43%

  lebar                  7            9,0    8,73 ± 0,56          3,03%
  botol                                                     
  ------------------------------------------------------------------------

Hasil pengukuran tinggi badan manual memiliki rata-rata 171,50 cm, cukup
dekat dengan tinggi sebenarnya 171 cm. Pengukuran otomatis dengan posisi
kaki utuh juga memberikan hasil yang mendekati nilai sebenarnya. Namun,
ketika kaki sedikit terpotong oleh frame, rata-rata hasil pengukuran
meningkat menjadi 175,24 cm.

Pada objek botol, rata-rata hasil pengukuran tinggi adalah 31,54 cm dari
ukuran sebenarnya 32 cm. Sementara itu, lebar botol terukur rata-rata
8,73 cm dari ukuran sebenarnya 9,0 cm.

### Perbandingan Stereo Camera dan Single Camera

Pengukuran single camera menggunakan jarak tetap 265 cm (`--single-z 265`). Sementara itu, jarak botol dari kamera berubah selama video direkam. Agar perbandingannya lebih jelas, hasil pengukuran botol dikelompokkan berdasarkan jarak aktual yang tercatat pada CSV.

**Pengukuran tinggi botol** (ukuran sebenarnya 32 cm):

| Jarak aktual botol | Jumlah data | Stereo (cm) | Error stereo | Single (cm) | Error single |
|---|---:|---:|---:|---:|---:|
| Sekitar 216–272 cm | 10 | 31,41 | 1,83% | 33,17 | 3,67% |
| Sekitar 68 cm | 2 | 32,19 | 0,58% | 123,14 | 284,81% |

**Pengukuran lebar botol** (ukuran sebenarnya 9,0 cm):

| Jarak aktual botol | Jumlah data | Stereo (cm) | Error stereo | Single (cm) | Error single |
|---|---:|---:|---:|---:|---:|
| Sekitar 191–248 cm | 5 | 8,88 | 1,31% | 10,90 | 21,13% |
| Sekitar 91–116 cm | 2 | 8,34 | 7,33% | 21,69 | 141,00% |

Pada pengukuran tinggi botol dengan jarak 216–272 cm, hasil kedua metode masih relatif berdekatan. Perbedaannya menjadi sangat besar ketika botol didekatkan hingga sekitar 68 cm. Single camera menghasilkan tinggi rata-rata 123,14 cm, padahal tinggi sebenarnya 32 cm. Stereo camera masih menghasilkan rata-rata 32,19 cm.

Pola yang sama terlihat pada pengukuran lebar. Saat botol berada sekitar 191–248 cm dari kamera, hasil single camera rata-rata 10,90 cm. Ketika botol berada sekitar 91–116 cm, hasilnya meningkat menjadi 21,69 cm. Sementara itu, hasil stereo pada kedua kelompok jarak tetap lebih dekat dengan ukuran sebenarnya.

Perbedaan ini terjadi karena single camera selalu menggunakan jarak asumsi 265 cm. Jika jarak objek berubah, skala ukuran yang dihitung ikut menyimpang. Stereo camera menghitung jarak berdasarkan disparity, sehingga ukuran objek lebih konsisten meskipun posisinya berubah.

Nilai error yang sangat besar pada pengukuran single camera bukan berarti metode ini selalu meleset sebesar itu. Nilai tersebut muncul terutama ketika objek berada jauh lebih dekat daripada jarak asumsi 265 cm. Karena itu, hasil sebaiknya dilihat berdasarkan kelompok jarak, bukan hanya dari rata-rata seluruh pengukuran.

## 9. Analisis dan Keterbatasan

Berdasarkan hasil pengujian, pengukuran menggunakan stereo camera cukup
mendekati ukuran sebenarnya. Error terkecil terdapat pada pengukuran
jarak subjek, yaitu 0,02%, sedangkan error terbesar pada pengukuran
utama terdapat pada lebar botol, yaitu 3,03%.

Beberapa hal yang memengaruhi hasil pengukuran adalah:

1.  **Kalibrasi kamera.** Nilai RMS stereo sebesar 0,288 px menunjukkan
    hasil kalibrasi yang baik. Ukuran kotak chessboard juga perlu diukur
    dengan benar karena berpengaruh terhadap skala hasil pengukuran.
2.  **Deteksi kaki pada pengukuran otomatis.** Ketika kaki sedikit
    terpotong oleh frame, tinggi badan terbaca lebih besar dengan error
    2,48%. Disparity pada area kaki kurang akurat karena tekstur kaus
    kaki abu-abu rendah. Akibatnya, posisi kaki terdeteksi lebih jauh
    daripada posisi sebenarnya. Pengukuran manual memberikan hasil yang
    lebih stabil.
3.  **Pengukuran lebar botol.** Hasil pengukuran lebar memiliki
    variasi lebih besar dibandingkan tinggi botol. Pemilihan titik pada
    kedua tepi botol masih dilakukan secara manual. Pergeseran satu
    piksel dapat memengaruhi hasil pengukuran, terutama pada objek
    berukuran kecil.
4.  **Kondisi kamera dan objek.** Kedua webcam tidak memiliki
    sinkronisasi hardware, sehingga objek yang bergerak cepat dapat
    menambah error. Resolusi 640 × 480 juga membatasi ketelitian,
    terutama saat objek berada jauh dari kamera. Selain itu, permukaan
    botol yang bening memiliki sedikit tekstur sehingga menyulitkan
    proses pencocokan gambar.
