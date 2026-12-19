from __future__ import annotations

import streamlit as st

from src.config import INDEX_DIR, MIN_SCORE, TOP_K
from src.qa import (
    STATUS_EMPTY_QUERY,
    STATUS_ERROR,
    STATUS_NOT_FOUND,
    STATUS_NO_INDEX,
    STATUS_OK,
    RetrievalResult,
    format_citation,
    retrieve,
)
from src.ui_helpers import IndexSummary, build_index, group_results_by_page
from src.vector_db import VectorDB, VectorDBError

st.set_page_config(page_title="PDFpadho", page_icon="📚")

st.title("PDFpadho")
st.caption(
    "Textbook Q&A Assistant. "
    "Search your own PDFs and see exactly which page the answer is on. "
    "This version shows the matching passages - no AI writes the answer, and no API key is needed."
)

if "db" not in st.session_state:
    db = VectorDB(index_dir=INDEX_DIR)
    try:
        db.load()
    except VectorDBError:
        # Ignore missing or incompatible saved indexes on startup; user can rebuild from the sidebar.
        pass
    st.session_state.db = db

if "summary" not in st.session_state:
    summary_init: IndexSummary | None = None
    st.session_state.summary = summary_init

if "last_result" not in st.session_state:
    result_init: RetrievalResult | None = None
    st.session_state.last_result = result_init

if "last_min_score" not in st.session_state:
    st.session_state.last_min_score = MIN_SCORE

with st.sidebar:
    st.header("1. Add your PDFs")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type="pdf",
        accept_multiple_files=True,
    )

    if st.button("Index documents"):
        if not uploaded_files:
            st.warning("Please upload at least one PDF first.")
        else:
            with st.spinner(
                "Reading and indexing your PDFs - the first run is slower because the model loads..."
            ):
                try:
                    summary = build_index(
                        [(f.name, f) for f in uploaded_files],
                        st.session_state.db,
                    )
                except VectorDBError as exc:
                    st.error(str(exc))
                else:
                    st.session_state.summary = summary
                    # Clear stale search output because the previous index was replaced.
                    st.session_state.last_result = None
                    st.success(
                        f"Indexed {summary.file_count} file(s), "
                        f"{summary.page_count} page(s), and "
                        f"{summary.chunk_count} passage(s)."
                    )
                    for message in summary.skipped:
                        st.warning(message)

    st.caption("Indexing replaces the previous index.")

    if st.session_state.db.is_ready:
        st.info(f"Index ready: {len(st.session_state.db)} passages")
    else:
        st.info("No index yet - upload PDFs and click Index documents.")

    st.header("2. Search settings")
    top_k = st.slider(
        "Number of passages to show",
        min_value=3,
        max_value=10,
        value=TOP_K,
    )
    with st.expander("Advanced"):
        min_score = st.slider(
            "Minimum similarity",
            min_value=0.10,
            max_value=0.60,
            value=MIN_SCORE,
            step=0.01,
            help=(
                "Passages scoring below this are treated as not found. "
                "Raise it for stricter results, lower it to see more."
            ),
        )

with st.form("ask_form"):
    question = st.text_input("Ask a question about your PDFs")
    submitted = st.form_submit_button("Ask")

if submitted:
    with st.spinner("Searching..."):
        st.session_state.last_result = retrieve(
            st.session_state.db,
            question,
            top_k=top_k,
            min_score=min_score,
        )
        st.session_state.last_min_score = min_score

last_result: RetrievalResult | None = st.session_state.last_result
if last_result is not None:
    if last_result.status in (STATUS_EMPTY_QUERY, STATUS_NO_INDEX):
        st.warning(last_result.message)
    elif last_result.status == STATUS_ERROR:
        st.error(last_result.message)
    elif last_result.status == STATUS_NOT_FOUND:
        st.info(last_result.message)
        if last_result.best_score is not None:
            used_min_score = st.session_state.last_min_score
            st.caption(
                f"Best similarity was {last_result.best_score:.2f}; "
                f"at least {used_min_score:.2f} is needed. "
                "Try different words, or lower the minimum similarity under Advanced."
            )
    elif last_result.status == STATUS_OK:
        st.success(last_result.message)
        groups = group_results_by_page(last_result.results)
        for group_idx, group in enumerate(groups):
            citation = format_citation(group.results[0].chunk)
            title = f"{citation} - best match {group.best_score:.2f}"
            with st.expander(title, expanded=(group_idx == 0)):
                for item in group.results:
                    st.caption(f"Similarity {item.score:.2f}")
                    st.text(item.chunk.text)
        st.caption(
            "Page numbers are the PDF's own page position, "
            "which may differ from the number printed on the page."
        )
