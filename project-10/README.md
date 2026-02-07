# Knowledge Distillation Framework

Train text classifiers with **zero manual labeling** — LLMs generate the training data, embeddings do the heavy lifting, and a lightweight linear classifier runs at production speed.

> *"The cool thing about Converseo was that it could train a classifier with almost no ground truth data... use the output of the LLM as the thing to train the linear classifier."* — Paul Burkard

---

## Prerequisites

- **Python 3.10+** (check with `python3 --version`)
- **pip** package manager
- **(Optional)** An [Anthropic API key](https://console.anthropic.com/) for real LLM generation. Without it the app runs in **demo mode** using placeholder examples.

---

## Quick Start

### 1. Navigate into the project folder

```bash
cd project-10
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> First run will also download the `all-MiniLM-L6-v2` sentence-transformer model (~80 MB) automatically on first use.

### 4. Set up environment variables (optional)

```bash
cp .env.example .env
```

Open `.env` and add your Anthropic API key if you want real LLM-generated examples:

```
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxx
```

If you skip this step, the app runs in **demo mode** with deterministic placeholder examples — the full pipeline still works end-to-end.

### 5. Run the server

```bash
python run.py
```

You should see output like:

```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process ...
```

### 6. Open the dashboard

Open your browser and go to:

```
http://127.0.0.1:8000
```

The interactive API docs are also available at:

```
http://127.0.0.1:8000/docs
```

---

## How to Use (Step-by-Step Walkthrough)

### Step 1 — Create a Taxonomy

1. Click **Taxonomy** in the sidebar
2. Click **"Load Sample (10 categories)"** to pre-fill 10 narrative categories, or add your own manually with **"+ Add Category"**
3. Click **"Create Taxonomy"**

### Step 2 — Generate Synthetic Examples

1. Click **Generate** in the sidebar
2. Select your taxonomy from the dropdown
3. Set number of examples per category (default: 50)
4. Click **"Generate Examples"**
5. The LLM (or demo placeholder) will create labeled examples for every category

### Step 3 — Train the Classifier

1. Click **Train** in the sidebar
2. Select the generation you just created
3. Optionally name your model
4. Click **"Train Model"**
5. A results modal will show accuracy, per-class precision/recall/F1, and a confusion matrix

### Step 4 — Classify New Texts

1. Click **Predict** in the sidebar
2. Select your trained model
3. Enter one or more texts (one per line) in the text area
4. Click **"Classify Texts"**
5. Each text gets a predicted category with confidence scores and a visual breakdown

### Step 5 — Evaluate

1. Click **Evaluate** in the sidebar
2. Select a model
3. Click **"Evaluate Model"**
4. See accuracy, sample count, and the full confusion matrix

---

## Project Structure

```
project-10/
├── app/
│   ├── main.py                  # FastAPI app entry point
│   ├── config.py                # Settings & environment config
│   ├── models/
│   │   └── schemas.py           # Pydantic request/response schemas
│   ├── routers/
│   │   ├── taxonomy.py          # /api/taxonomy endpoints
│   │   ├── generation.py        # /api/generation endpoints
│   │   ├── training.py          # /api/training endpoints
│   │   ├── prediction.py        # /api/prediction endpoints
│   │   ├── evaluation.py        # /api/evaluation endpoints
│   │   ├── clustering.py        # /api/clustering endpoints
│   │   └── dashboard.py         # /api/dashboard endpoints
│   ├── services/
│   │   ├── embeddings.py        # Sentence-transformer encoding & clustering
│   │   ├── generator.py         # LLM synthetic example generation
│   │   ├── classifier.py        # Linear classifier (train/predict/save/load)
│   │   ├── evaluation.py        # Evaluation metrics & harness
│   │   └── store.py             # In-memory + file-backed data store
│   ├── static/
│   │   ├── css/style.css        # Dashboard styles
│   │   └── js/app.js            # Dashboard frontend logic
│   └── templates/
│       └── index.html           # Main dashboard HTML
├── data/
│   └── taxonomies/              # Saved taxonomy YAML files
├── trained_models/              # Saved classifier .joblib files
├── .env.example                 # Environment variable template
├── requirements.txt             # Python dependencies
├── run.py                       # Server entry point
└── README.md                    # This file
```

---

## API Endpoints

| Method | Endpoint                  | Description                          |
| ------ | ------------------------- | ------------------------------------ |
| GET    | `/`                       | Web dashboard UI                     |
| GET    | `/health`                 | Health check                         |
| GET    | `/docs`                   | Interactive API documentation        |
| POST   | `/api/taxonomy/`          | Create a taxonomy                    |
| GET    | `/api/taxonomy/`          | List all taxonomies                  |
| GET    | `/api/taxonomy/{id}`      | Get a taxonomy by ID                 |
| DELETE | `/api/taxonomy/{id}`      | Delete a taxonomy                    |
| POST   | `/api/generation/`        | Generate synthetic examples          |
| GET    | `/api/generation/`        | List all generations                 |
| GET    | `/api/generation/{id}`    | Get a generation by ID               |
| POST   | `/api/training/`          | Train a classifier                   |
| GET    | `/api/training/`          | List all trained models              |
| GET    | `/api/training/{id}`      | Get model metadata                   |
| POST   | `/api/prediction/`        | Classify texts                       |
| POST   | `/api/evaluation/`        | Evaluate a model                     |
| POST   | `/api/clustering/`        | Discover concepts via clustering     |
| GET    | `/api/dashboard/status`   | Dashboard stats                      |

---

## Configuration

All settings can be overridden via environment variables or a `.env` file:

| Variable                        | Default                  | Description                              |
| ------------------------------- | ------------------------ | ---------------------------------------- |
| `ANTHROPIC_API_KEY`             | (empty)                  | Anthropic API key for LLM generation     |
| `LLM_MODEL`                    | `claude-sonnet-4-20250514`     | Claude model to use                      |
| `EMBEDDING_MODEL`              | `all-MiniLM-L6-v2`      | Sentence-transformer model               |
| `DEFAULT_EXAMPLES_PER_CATEGORY`| `50`                     | Default synthetic examples per category  |
| `CLASSIFIER_MAX_ITER`          | `1000`                   | Max iterations for logistic regression   |
| `CLASSIFIER_C`                 | `1.0`                    | Regularization strength                  |
| `TEST_SPLIT`                   | `0.2`                    | Train/test split ratio                   |

---

## Troubleshooting

| Issue | Solution |
| ----- | -------- |
| `ModuleNotFoundError` | Make sure venv is activated: `source venv/bin/activate` |
| Port 8000 already in use | Kill the process or change port: `uvicorn app.main:app --port 8080` |
| Slow first request | The embedding model downloads on first use (~80 MB). Subsequent requests are fast. |
| Low accuracy in demo mode | Placeholder examples are repetitive. Use a real API key for diverse LLM-generated data. |
| `ANTHROPIC_API_KEY` error | Check your `.env` file or export the variable: `export ANTHROPIC_API_KEY=sk-ant-...` |

---

## Tech Stack

- **FastAPI** — async web framework with auto-generated docs
- **Sentence-Transformers** — `all-MiniLM-L6-v2` for text embeddings
- **scikit-learn** — Logistic Regression classifier, metrics, and evaluation
- **Anthropic Claude** — LLM-powered synthetic example generation
- **HDBSCAN / UMAP** — Unsupervised clustering and visualization
- **Pydantic** — Data validation and settings management

---

## Team

| Role    | Name    |
| ------- | ------- |
| Lead    | Hasnat  |
| Member  | Taiabur |
| Member  | Adib    |
