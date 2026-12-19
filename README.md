# PDFpadho

**Ask questions about your own PDFs and see exactly which page the answer is on.**

PDFpadho lets you search dense textbooks, lecture notes, and research papers in plain English instead of manually Ctrl+F-ing through a 40-page PDF. It is a free, retrieval-only app: it finds the most relevant passages and shows them with the file name and page number, so you can read and verify every claim straight from the source. No AI writes an answer, and after the first model download it runs completely offline on your computer.

## Screenshots

![A question with matching passages and page citations](docs/screenshots/found-answer.png)
*A question with matching passages and page citations.*

![A question the documents do not cover](docs/screenshots/not-found.png)
*A question the documents do not cover.*

## Features

- Upload one or more PDFs at a time.
- Ask questions in plain English.
- Shows matching passages with citations like `(cn notes.pdf, p. 34)` and similarity scores.
- Displays the full passage text, grouped by page in reading order.
- Slider for the number of passages to show.
- Adjustable minimum similarity threshold under **Advanced**.
- Replies `"I couldn't find this in the uploaded documents."` when nothing is similar enough.
- Saves the FAISS index locally and reloads it on restart.
- Works offline after the first run.

## How It Works

```text
PDF -> pages -> chunks -> vectors -> FAISS -> passages with page numbers
```

1. Each PDF is read page by page with `pypdf`, keeping the file name and 1-based page number on every piece of text.
2. Extracted text is cleaned and split into chunks of about 1000 characters with 150 overlap. Each page is split separately so a chunk never mixes two pages.
3. Each chunk is turned into a vector locally with `sentence-transformers` (`all-MiniLM-L6-v2`).
4. Vectors are stored in a FAISS index saved in the `faiss_index/` folder.
5. For a question, the closest chunks are found by cosine similarity.
6. Passages scoring below the minimum similarity (`0.30` by default, adjustable in the app) are treated as "not found".
7. Matching passages are grouped by page and shown in order.

## Setup

**Built with:** Python 3.10+ (tested on 3.10), Streamlit, pypdf, `langchain-text-splitters`, `sentence-transformers` (`all-MiniLM-L6-v2`), FAISS (CPU), numpy, and pytest.

Clone the repo and create a virtual environment:

```bash
git clone https://github.com/chinmay2705r/PDFpadho.git
cd PDFpadho
python -m venv .venv
```

Activate the virtual environment:

- **Windows:**
  ```powershell
  .venv\Scripts\activate
  ```
- **Mac / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install dependencies and run the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the embedding model (about 90 MB). Installing the dependencies also needs a few GB of disk space because of PyTorch. After that, the app runs offline.

## Using It

1. Upload one or more PDFs in the sidebar.
2. Click **Index documents**.
3. Type a question and click **Ask** (or press Enter).
4. Open the page sections to read the matching passages.

Indexing again replaces the previous saved index.

## Error Handling

- Corrupted, empty, or password-protected PDFs are skipped with a message while the other files still work.
- Scanned PDFs with no text get a message explaining that they need OCR.
- An empty question shows a warning.
- Asking before indexing shows a warning.

## Running the Tests

```bash
pytest
```

The tests use a fake embedder, so they need no model download.

## Project Structure

```text
PDFpadho/
  app.py                # Streamlit UI
  requirements.txt      # Python packages
  src/
    config.py           # Shared settings and defaults
    pdf_loader.py       # Reads PDFs page by page
    splitter.py         # Cleans text and splits pages into chunks
    vector_db.py        # Builds, saves, loads, and searches the FAISS index
    qa.py               # Retrieval logic, statuses, and citations
    ui_helpers.py       # Indexing pipeline and page grouping
  tests/                # Unit, UI, and end-to-end tests
  docs/
    screenshots/        # Screenshots used in this README
```

## Known Limitations

- No OCR, so scanned PDFs do not work.
- Page numbers are the PDF's own page position, not the number printed on the page.
- No written answers — it shows passages and you read them.
- Results depend on retrieval quality, so rephrasing a question can help.
- The `0.30` threshold was chosen from tests on one set of lecture notes and may need adjusting for other documents.

## Future Work

- OCR for scanned PDFs.
- Optional LLM-written answers.
- HyDE query expansion.
- Showing neighbouring passages for more context.
- Filtering by document.
- A reranker.
- Chat memory for follow-up questions.
