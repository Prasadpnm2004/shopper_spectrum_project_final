# How to Run This Project on Windows PowerShell

## 1. Open project folder

```powershell
cd shopper_spectrum_project
```

## 2. Create virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

## 3. Install requirements

```powershell
pip install -r requirements.txt
```

## 4. Add dataset

Copy your dataset into the `data` folder and rename it as one of these:

```text
data/online_retail.csv
```

or

```text
data/online_retail.xlsx
```

## 5. Train the model

```powershell
python src/train.py
```

## 6. Run Streamlit app

```powershell
streamlit run app.py
```

## 7. Open app

Streamlit will show a local URL like:

```text
http://localhost:8501
```

Open it in your browser.
