# Catalog Deduplication & Attribute Normalization Engine

A Python and FastAPI service for detecting duplicate product listings, separating product variations from exact duplicates, and normalizing inconsistent seller attributes into canonical units.

## Architecture

![System Architecture](docs/architecture.png)

## What It Does

1. **Attribute normalization (`src/normalizer.py`):** Extracts and standardizes `color`, `storage_gb` (`TB → GB`), `volume_ml` (`L / oz → ml`), `weight_grams` (`kg → g`), and `screen_size_inches` into a Pydantic schema.
2. **Pair matching (`src/matcher.py`):** Compares product titles using a TF-IDF n-gram cosine baseline (`BaselineMatcher`) and a semantic matcher (`SemanticMatcher`) powered by `sentence-transformers` (`all-MiniLM-L6-v2`), with a `HashingVectorizer` (384-dim n-gram) fallback when `sentence-transformers` is not installed.
3. **Decision rules:**
   - `EXACT_DUPLICATE` — cosine similarity `>= 0.85` with **no** conflicting normalized attributes
   - `POTENTIAL_VARIATION` — cosine similarity `>= 0.65`, or `>= 0.85` with conflicting color, storage, or volume (`> 50 ml` difference)
   - `DISTINCT` — cosine similarity `< 0.65`
4. **REST API (`api/main.py`):**
   - `GET /health`
   - `POST /api/v1/match`
   - `POST /api/v1/normalize`

## Dataset Size & Test Methodology

- **Dataset (`data/sample_products.json`):** **8 synthetic product listings** across electronics, mobile devices, drinkware, and accessories using fictional brand names (`AeroSound`, `NovaMobile`, `ThermoSip`, `VoltCore`).
- **Evaluation pairs (`src/evaluate.py`):** **6 manually annotated ground-truth pairs**:
  - 2 `EXACT_DUPLICATE` pairs (`PROD_001 & PROD_002`, `PROD_006 & PROD_007`)
  - 2 `POTENTIAL_VARIATION` pairs (`PROD_001 & PROD_003` — color change; `PROD_004 & PROD_005` — storage change)
  - 2 `DISTINCT` pairs (`PROD_001 & PROD_008`, `PROD_004 & PROD_008`)
- **Thresholds tested:**
  - Baseline (`TF-IDF` n-grams `(1, 2)` with English stop-word removal): `>= 0.70` duplicate, `>= 0.40` variation, `< 0.40` distinct.
  - Semantic (`all-MiniLM-L6-v2` or `HashingVectorizer` fallback + normalized attribute delta): `>= 0.85` duplicate (no attribute conflict), `>= 0.65` variation, `< 0.65` distinct.
- **Metrics reported:** Exact-match classification accuracy (`correct / 6`), plus per-pair `p50` and `p95` wall-clock latency (`time.perf_counter()`).
- **Important limitation:** Because there are only 6 synthetic pairs, `src/evaluate.py` is a **smoke test and latency check**, not a statistically meaningful benchmark. When run without `sentence-transformers` installed (`HashingVectorizer` fallback), both the baseline and fallback matcher scored **50.0% (3/6)**. Run with `sentence-transformers` installed for true neural embedding results.

## Screenshots & Output

### Live FastAPI Endpoint Responses
![Live API Responses](docs/api_responses.png)

### Evaluation Script Output (Fallback Mode)
![Evaluation Output](docs/evaluation_output.png)

## Project Structure

```
catalog-dedup/
├── api/
│   └── main.py                 # FastAPI service (/health, /api/v1/match, /api/v1/normalize)
├── data/
│   └── sample_products.json    # 8 synthetic sample product listings
├── docs/
│   ├── architecture.png        # System architecture diagram
│   ├── api_responses.png       # Live FastAPI endpoint probe output
│   └── evaluation_output.png   # src/evaluate.py output (fallback mode)
├── src/
│   ├── __init__.py
│   ├── matcher.py              # TF-IDF baseline & semantic matcher
│   ├── normalizer.py           # Regex & Pydantic unit/attribute normalizer
│   └── evaluate.py             # Evaluation script over 6 annotated pairs
├── tests/
│   └── test_pipeline.py        # 5 Pytest unit tests
├── Dockerfile
├── requirements.txt
└── README.md
```

## Quickstart

```bash
git clone https://github.com/rachitpatidar900-code/Catalog_Deduplication_and_Attribute_Normalization_Engine.git
cd Catalog_Deduplication_and_Attribute_Normalization_Engine

python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### Run Unit Tests
```bash
pytest tests/ -v
```

### Run Evaluation Script
```bash
python -m src.evaluate
```

### Start the API Server
```bash
uvicorn api.main:app --reload --port 8000
```
Interactive OpenAPI docs: `http://localhost:8000/docs`.

## Docker

```bash
docker build -t catalog-dedup:latest .
docker run -p 8000:8000 catalog-dedup:latest
```

## License
MIT License
