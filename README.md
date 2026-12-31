# Remote Work Health Impact & Burnout Analytics

Analisis Dampak Sistem Kerja **Onsite, Hybrid, dan Remote** terhadap Tingkat Burnout, Isolasi Sosial, Kesehatan Mental, dan Keluhan Fisik (Kaggle → Google Colab → GitHub → Streamlit Community Cloud)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iiijul/remotework/blob/main/kaggle_colab_github_streamlit.ipynb)
[![Panduan PDF](https://img.shields.io/badge/Panduan%20Replikasi-PDF-D93025?style=flat&logo=adobeacrobatreader&logoColor=white)](https://github.com/iiijul/remotework/blob/main/Panduan_Replikasi_Project.pdf)
[![Dataset Kaggle](https://img.shields.io/badge/Kaggle-Dataset%202025-20BEFF?style=flat&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/pratyushpuri/remote-work-health-impact-survey-2025)
[![Streamlit](https://img.shields.io/badge/Deploy-Streamlit%20Community%20Cloud-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://share.streamlit.io)

---

## Ringkasan Proyek

- **Dataset Kaggle:** [`pratyushpuri/remote-work-health-impact-survey-2025`](https://www.kaggle.com/datasets/pratyushpuri/remote-work-health-impact-survey-2025) — **3.157 responden** (14 kolom, 0 duplikat), periode 1–26 Juni 2025.
- **Temuan Utama EDA:**
  - **High Burnout:** Remote **46,4%** · Hybrid **35,7%** · Onsite **26,4%**
  - **Rata-rata Isolasi Sosial (1–5):** Remote **3,50** · Hybrid **2,75** · Onsite **2,38**
  - **Keluhan Fisik Terbanyak:** *Eye Strain* (1.604), *Back Pain* (1.563), *Shoulder Pain* (1.507)
- **Output Model:** `models/burnout_model.joblib` & `models/model_benchmark.json`
- **Model Terpilih:** **Extra Trees Classifier** (dari benchmark 5 model: Logistic Regression, Random Forest, Extra Trees, Gradient Boosting, SVC RBF)
  - 5-Fold CV Accuracy: **44,00% ± 1,54%** · CV ROC-AUC OvR: **56,39%**
  - Holdout Test Accuracy: **42,56%** · Test ROC-AUC OvR: **53,34%**
  - Catatan transparansi: baseline kelas mayoritas (`Medium`) adalah 43,3% (acak 3 kelas = 33,3%). Fitur paling berpengaruh adalah `Work_Arrangement` (23,8%), `Job_Role` (18,1%), `Industry` (11,5%), dan `Mental_Health_Status` (10,8%).
- **Audit Data Leakage 4-Lapis:** deduplikasi sebelum split (`3.157 → 3.157`), `train_test_overlap: 0`, kolom target/`Survey_Date` dieksklusi, pipeline `sklearn` terisolasi.

### Fitur Dashboard 4-Tab (`app.py`)
1. **Ringkasan & EDA** — KPI utama, ringkasan per sistem kerja, audit kualitas data, temuan utama, dan keluhan fisik terbanyak.
2. **Dashboard Analitik** — Filter sidebar (sistem kerja, region, industri, usia), 4 KPI, dan 4 grafik Plotly zero-overlap.
3. **Modeling & Simulator** — Audit Leakage 4-Lapis, benchmark 5 model (5-Fold CV vs Test), Feature Importance, simulator prediksi `Burnout_Level`, dan simulasi sensitivitas Onsite vs Hybrid vs Remote.
4. **Data & Cara Replikasi** — Pratinjau data terfilter, ekspor CSV, arsitektur tech stack, dan panduan push aman ke GitHub.

---

## Menjalankan Secara Lokal

```bash
git clone https://github.com/iiijul/remotework.git
cd remotework
pip install -r requirements.txt
streamlit run app.py
```

Untuk melatih ulang model dari awal:

```bash
python train_model.py
```

---

## Push Aman dari Google Colab (Tanpa Menyimpan Token di URL)

Simpan GitHub PAT di **Colab Secrets** dengan nama `GITHUB_TOKEN` (atau `github_token`), lalu jalankan:

```python
import base64, subprocess
from google.colab import userdata

try:
    token = userdata.get("GITHUB_TOKEN")
except Exception:
    token = userdata.get("github_token")

auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
subprocess.run(
    ["git", "-c", f"http.extraheader=AUTHORIZATION: basic {auth}", "push", "-u", "origin", "main"],
    check=True,
)
```

---

## Struktur Repository

```text
remotework/
├── app.py                               # Aplikasi Streamlit 4-tab (Light/Dark Mode)
├── train_model.py                       # Script training, audit leakage & benchmark 5-Fold CV
├── kaggle_colab_github_streamlit.ipynb  # Notebook end-to-end Google Colab
├── requirements.txt                     # Daftar dependensi Python
├── .streamlit/config.toml               # Konfigurasi tema dasar Light Mode
├── data/                                # Dataset CSV hasil akuisisi Kaggle
└── models/                              # Model terlatih (.joblib) & metadata benchmark
```
