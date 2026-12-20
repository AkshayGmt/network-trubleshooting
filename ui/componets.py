import streamlit as st


def page_header():
    st.title("📡 Network Troubleshooting Assistant")
    st.caption("Phase 1 • PDF Upload & Text Extraction")


def upload_pdf():
    return st.file_uploader(
        "Upload Network Documentation",
        type=["pdf"]
    )


def document_statistics(stats):

    c1, c2, c3 = st.columns(3)

    c1.metric("Pages", stats["pages"])
    c2.metric("Words", stats["words"])
    c3.metric("Characters", stats["characters"])


def extracted_text(text):
    st.subheader("Extracted Text")
    st.text_area(
        "",
        value=text,
        height=500
    )
