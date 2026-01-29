\## 🧠 Machine Learning Pipeline



\### 1️⃣ Data Preprocessing



Implemented using \*\*scikit-learn Pipelines\*\* and \*\*ColumnTransformer\*\* to ensure reproducibility and prevent data leakage.



\*\*Numeric features\*\*

\- Split by skewness:

&nbsp; - Low skew → mean imputation

&nbsp; - Medium skew → median imputation

&nbsp; - High skew → `log1p` transformation

\- Standard scaling



\*\*Ordinal categorical features\*\*

\- Explicit order mapping (e.g., Poor → Excellent)

\- Missing values handled separately when `"None"` has semantic meaning

\- Encoded using `OrdinalEncoder`



\*\*Nominal categorical features\*\*

\- Missing values handled using:

&nbsp; - `"None"` for structural missingness

&nbsp; - Mode imputation otherwise

\- One-hot encoding with `handle\_unknown="ignore"`



All preprocessing is \*\*fully encapsulated in the pipeline\*\* to avoid data leakage between training and inference.



---



\### 2️⃣ Models Trained



All models were evaluated using \*\*5-fold cross-validation\*\* with the same evaluation metric.



| Model | CV RMSE (log) | Notes |

|-----|---------------|------|

| Linear Regression | ~0.123 | Strong baseline |

| Ridge Regression | \*\*Best\*\* | Handles multicollinearity well |

| Lasso Regression | ~0.129 | Feature selection |

| XGBoost | ~0.13 | Tuned gradient boosting |

| Neural Network (Keras) | ~0.24 | Demonstrated but underperformed |



📌 \*\*Final selected model:\*\* \*\*Ridge Regression\*\*  

Chosen based on lowest cross-validated RMSE and overall stability.



---



\### 3️⃣ Model Selection \& Saving



The final model is saved as a \*\*single pipeline\*\* containing:

\- Preprocessing

\- Trained estimator



Saved artifacts in `/models`:

\- `best\_model.pkl`

\- `train\_columns.json`

\- `default\_row.json`

\- `best\_model\_meta.txt`



This setup ensures \*\*reproducible inference and deployment\*\*.



---



\## 🚀 Streamlit App



An interactive Streamlit web application allows users to:

\- Adjust a small set of \*\*high-impact features\*\*

\- Automatically fill remaining features using training defaults

\- Predict house prices in real time



\*\*Key features\*\*

\- Clean, user-friendly UI

\- Dropdowns for categorical inputs

\- Robust handling of missing values

\- Same preprocessing pipeline used in training (no data drift)



---



\## ▶️ How to Run Locally



\### 1️⃣ Clone the repository

```bash

git clone https://github.com/your-username/housing-price-prediction.git

cd housing-price-prediction

```



\### 2️⃣ Create and activate virtual environment (Windows)

```powershell

python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

```



\### 3️⃣ Install dependencies

```bash

pip install -r requirements.txt

```



\### 4️⃣ Train the model

```bash

python -m src.train

```



\### 5️⃣ Generate Kaggle submission

```bash

python -m src.predict

```



Submission file:

```text

submission/submission.csv

```



\### 6️⃣ Run Streamlit app

```bash

streamlit run app/streamlit\_app.py

```



---



\## 📁 Project Structure



```

housing-price-prediction/

├─ data/

├─ models/

├─ reports/

├─ notebooks/

├─ src/

│  ├─ data.py

│  ├─ preprocess.py

│  ├─ train.py

│  ├─ predict.py

│  ├─ config.py

│  └─ utils.py

├─ app/

│  └─ streamlit\_app.py

├─ submission/

├─ README.md

└─ requirements.txt

```



