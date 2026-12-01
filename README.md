# Semantic Search Engine Using Transformer-Based Sentence Embeddings

A local semantic search app for academic PDFs. Upload PDFs, ask natural-language questions, and get the top 5 relevant passages with source name, page number, and a clearly labeled similarity score.

## Tech stack
Python, Streamlit, Sentence-Transformers (`all-MiniLM-L6-v2`), FAISS, PyMuPDF, NumPy, scikit-learn.

## How it works
1. PyMuPDF extracts text from each PDF page.
2. Text is split into 100-word chunks with 20-word overlap to reduce the risk of exceeding the model's input length.
3. The pretrained Sentence Transformer converts each chunk into a 384-dimensional normalized embedding.
4. FAISS `IndexFlatIP` stores vectors; inner product between normalized vectors equals cosine similarity.
5. The query is embedded using the same model and the top 5 nearest passages are retrieved.
6. TF-IDF keyword search is included as a baseline for comparison.

## Windows setup (VS Code)
Use Python 3.10, 3.11, or 3.12. In VS Code, open the project folder and run these commands in the terminal:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the app
```powershell
python -m streamlit run app.py
```

## Run evaluation
Open a second terminal, activate the environment, then run:
```powershell
python evaluation.py
```

The evaluation compares TF-IDF and semantic search using Top-1 Accuracy, Recall@3, Recall@5, and MRR. Results are computed when you run the script; do not copy invented values into the report.

## Notes
- The first run downloads the model (internet required once); subsequent runs use the local cache.
- Supports text-based PDFs. Scanned/image-only PDFs need OCR, which is not included.
- Everything runs locally; no API key is required.
- Scores are similarity/ranking scores, not probabilities or guaranteed correctness.
