# Customer Churn Analysis

A local implementation of the customer churn workflow in the provided Colab notebook.

## Setup

Use Python 3.12 for this project. Python 3.14 is not recommended because the
current Windows environment blocks compiled scikit-learn binaries built for it.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

Place `A1_customer_churn.csv` in this directory, then run:

```powershell
python churn_analysis.py
```

Or provide explicit paths:

```powershell
python churn_analysis.py "C:\path\to\A1_customer_churn.csv" --output output --threshold 0.3
```

The script runs cross-validation across logistic regression, decision tree, random forest, and XGBoost. It trains the XGBoost model, evaluates it using a configurable probability threshold, and writes CSV, Excel, and PNG outputs to `output/`.

## Run the API with Docker

Build the image from the project directory:

```powershell
docker build -t myapp .
```

The container runs FastAPI under Gunicorn with a Uvicorn ASGI worker. It listens
on the `PORT` environment variable, defaulting to port 80.

Start the API:

```powershell
docker run --rm `
  -p 8000:80 `
  -v "${PWD}\output:/output" `
  myapp
```

Open `http://localhost:8000/docs` to try the API. Upload the churn CSV to
`POST /analyze`; the response includes metrics and artifact download links.
Generated reports are also saved under the host's `output` folder. To use a
different container port, set `PORT` and map the host port to it.

## Deploy to Vercel

Vercel detects the FastAPI application in `app.py`. Install and authenticate
the Vercel CLI, then deploy:

```powershell
npm install -g vercel
vercel login
vercel --prod
```

Vercel stores generated reports in temporary function storage; use report
download links soon after analysis. The Docker deployment keeps reports in
the mounted `/output` directory.
