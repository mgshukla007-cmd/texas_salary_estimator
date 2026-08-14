# Texas State Payroll Estimator

A civic/government-dossier styled web app that estimates annual compensation
for a Texas state government position, trained on 149,481 public payroll
records across 113 agencies (Random Forest Regressor, size-capped for a
GitHub-deployable model, test MAE ≈ $3,011, R² ≈ 0.910). See
`Final_Texas_Salary_Prediction.ipynb` for the full EDA, model comparison,
and business report.

The form loads pre-filled with a real record from the dataset, so a visitor
can click **Generate Compensation Estimate** immediately for a demo, or
change the job title, agency, hours, tenure, or employment terms to price a
custom position.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit frontend + inference logic |
| `texas_salary_pipeline.joblib` | Frozen Random Forest model, encoders/lookups, and display metadata — produced once by `train_pipeline.py` |
| `train_pipeline.py` | Reproduces the notebook's exact preprocessing/feature-engineering and refits the tuned model. Not needed to deploy — included for transparency |
| `requirements.txt` | Python dependencies |

The app never re-trains on startup — it only loads the frozen `.joblib`
file, so it starts instantly.

---

## Deploy to Streamlit Community Cloud (step by step)

Same free host used for the previous project — no card required, and it's
Streamlit's own official hosting.

### Part 1 — put the files on GitHub

1. If you don't already have one, create a free account at
   **github.com/join**.
2. Click the **+** icon (top right) → **New repository**. Name it e.g.
   `texas-salary-estimator`. Set it **Public**. Skip the
   README/gitignore/license checkboxes (already included here). Click
   **Create repository**.
3. On the empty repo page, click **uploading an existing file** and drag
   in:
   - `app.py`
   - `texas_salary_pipeline.joblib`
   - `requirements.txt`
   - `README.md`

   Click **Commit changes**.

   (`train_pipeline.py` and `.gitignore` are optional extras — upload them
   too if you'd like the repo to show the full pipeline.)

### Part 2 — deploy

4. Go to **share.streamlit.io**, sign in with **Continue with GitHub**.
5. Click **Create app** → **Deploy a public app from GitHub**.
6. Fill in:
   - **Repository**: `<your-username>/texas-salary-estimator`
   - **Branch**: `main`
   - **Main file path**: `app.py`
7. Optional: choose a custom subdomain under the URL field.
8. Click **Deploy**. It installs dependencies and opens automatically in
   1–2 minutes.

### Your link
`https://<your-chosen-subdomain>.streamlit.app`

### Updating later
Push a new commit to the GitHub repo — Community Cloud redeploys
automatically.

---

## Running locally (optional, to preview first)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Methodology summary

- **Target:** `ANNUAL` salary, IQR-capped (not removed) since high earners
  were confirmed to be genuine senior/specialist roles, not data errors.
- **Features (14):** job title (label-encoded, 1,422 categories), agency
  code, hourly rate, hours/week, years of experience (derived from hire
  date), classification/regularity/full-time flags (decomposed from an
  11-category `STATUS` field), ethnicity and gender (one-hot).
- **Leakage removed:** `MONTHLY` (≈ `ANNUAL`/12) and `summed_annual_salary`
  (99.99% identical to `ANNUAL`) were identified via correlation analysis
  and dropped before modeling.
- **Models compared:** Linear Regression (baseline, R² 0.29), Decision Tree
  (R² 0.90), Random Forest (R² 0.93 untuned, selected architecture),
  HistGradientBoosting (R² 0.87 tuned). The notebook's own tuned Random
  Forest search (unlimited tree depth) reaches R² 0.93 but serializes to a
  ~300MB file — far above GitHub's 25MB web-upload limit. This app uses
  the same architecture and features with tree depth and leaf size capped,
  which trims the model to ~22MB at a modest cost (R² 0.910,
  MAE $3,011 vs $2,554 untouched). The notebook itself reports the
  full-accuracy numbers.
- **Top drivers:** job title (62.7% importance), agency (15.7%), experience
  (13.8%) — together over 92% of the model's decision weight.

Full EDA, hyperparameter search, validation (5-fold CV, ARI vs job-family
labels), and the business write-up are in the notebook.
