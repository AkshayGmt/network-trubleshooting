from pathlib import Path

import streamlit as st

from ingestion.pdf_loader import PDFLoader
from ingestion.pipeline import IngestionPipeline
from indexing.pipeline import IndexingPipeline
from retrieval.pipeline import RetrievalPipeline
from llm.pipeline import LLMPipeline
import os 
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("HF_API_KEY")
print("HF_API_KEY:", os.getenv("HF_API_KEY"))
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@st.cache_resource
def load_pipelines():
    """
    Load heavy objects only once.
    """

    ingestion = IngestionPipeline()
    indexing = IndexingPipeline()

    return ingestion, indexing


def load_css():

    st.markdown(
        """
<style>

.main > div{
    padding-top:2rem;
}

.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
}

div[data-testid="metric-container"]{
    border:1px solid #dddddd;
    border-radius:12px;
    padding:15px;
    background:#fafafa;
}

.stButton>button{
    width:100%;
    border-radius:10px;
    height:48px;
    font-size:16px;
}

</style>
""",
        unsafe_allow_html=True,
    )


def main():

    st.set_page_config(
        page_title="Network Engineering RAG Assistant",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    load_css()

    st.title("📡 Network Engineering RAG Assistant")

    st.caption(
        "Hybrid Retrieval • FAISS • BM25 • CrossEncoder • Qwen 3"
    )

    st.divider()

    with st.sidebar:

        st.title("📊 Dashboard")

        st.divider()

        st.subheader("Pipeline Status")

        upload_status = st.empty()
        extraction_status = st.empty()
        ingestion_status = st.empty()
        indexing_status = st.empty()
        retrieval_status = st.empty()
        llm_status = st.empty()

        st.divider()

        st.subheader("Progress")

        progress = st.progress(0)

        st.divider()

        st.subheader("Document")

        sidebar_stats = st.empty()

    left, right = st.columns(
        [1, 2],
        gap="large",
    )

    with left:

        st.subheader("📂 Upload PDF")

        uploaded_file = st.file_uploader(
            "Choose PDF",
            type=["pdf"],
        )

    if uploaded_file is None:

        st.info("Upload a PDF to begin.")

        return

    upload_status.success("✅ PDF Uploaded")

    progress.progress(10)

    save_path = UPLOAD_DIR / uploaded_file.name

    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    loader = PDFLoader(save_path)

    with st.spinner("📖 Extracting PDF..."):

        document = loader.extract_text()

    extraction_status.success(
        "✅ Extraction Complete"
    )

    progress.progress(30)

    with right:

        st.subheader("📊 Document Statistics")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Pages",
            document["pages"],
        )

        c2.metric(
            "Words",
            document["words"],
        )

        c3.metric(
            "Characters",
            document["characters"],
        )

    sidebar_stats.info(
        f"""
📄 Pages : {document['pages']}

📝 Words : {document['words']}

🔤 Characters : {document['characters']}
"""
    )

    ingestion, indexing = load_pipelines()

    with st.spinner("✂️ Chunking document..."):

        indexed_chunks = ingestion.run(
            document_path=str(save_path),
            text=document["text"],
        )
        print(type(indexed_chunks[0]))
        print(indexed_chunks[0])


    ingestion_status.success(
        "✅ Chunking Complete"
    )

    progress.progress(55)

    with st.spinner("🧠 Generating embeddings..."):

        stats = indexing.build_indexes(
            indexed_chunks
        )

    indexing_status.success(
        "✅ Index Built"
    )

    progress.progress(80)

    retrieval = RetrievalPipeline(
        indexing.faiss,
        indexing.bm25,
    )

    retrieval_status.success(
        "✅ Retrieval Ready"
    )

    llm = LLMPipeline(retrieval)

    llm_status.success(
        "✅ Qwen Ready"
    )

    progress.progress(100)

    st.divider()
        # ==========================================================
    # Ask Question
    # ==========================================================

    st.subheader("💬 Ask Questions")

    question = st.text_input(
        "Ask anything about the uploaded document",
        placeholder="Example: What is OSPF?",
    )

    ask = st.button(
        "🚀 Ask",
        use_container_width=True,
    )

    if ask:

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

            st.stop()

        with st.spinner("🤖 Thinking..."):

            response = llm.generate(question)

        st.divider()

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            st.markdown(response.answer)

        st.divider()

        st.subheader("📚 Source Citations")

        if response.citations:

            for citation in response.citations:

                col1, col2 = st.columns(
                    [2, 1]
                )

                with col1:

                    st.info(
                        f"📄 Chunk {citation.chunk_id}"
                    )

                with col2:

                    st.metric(
                        "Similarity",
                        f"{citation.score:.3f}",
                    )

        else:

            st.warning(
                "No citations available."
            )

        st.divider()

        with st.expander(
            "📄 Extracted Document Text",
            expanded=False,
        ):

            st.text(
                document["text"]
            )

        with st.expander(
            "📦 Indexed Chunks",
            expanded=False,
        ):

            for chunk in indexed_chunks:

                st.markdown(
                    f"### Chunk {chunk.chunk_id}"
                )

                st.write(chunk.text)

                st.divider()

        with st.expander(
            "📈 Index Statistics",
            expanded=False,
        ):

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Chunks",
                stats["embedded_chunks"],
            )

            c2.metric(
                "FAISS",
                stats["faiss_vectors"],
            )

            c3.metric(
                "BM25",
                stats["bm25_documents"],
            )

    st.divider()

    st.caption(
        "📡 Network Engineering RAG Assistant | "
        "Powered by Streamlit • SentenceTransformers • "
        "FAISS • BM25 • CrossEncoder • Qwen 3"
    )


if __name__ == "__main__":
    main()