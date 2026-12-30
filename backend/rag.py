from pathlib import Path
from typing import List, Dict, Any

from haystack import Pipeline
from haystack.components.converters import PyPDFToDocument, TextFileToDocument
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack_integrations.components.embedders.sentence_transformers import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.builders import ChatPromptBuilder
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack_integrations.components.generators.google_genai import (
    GoogleGenAIChatGenerator,
)

DOCS_DIR = Path(__file__).parent / "docs"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Global store & pipelines (initialized once)
document_store = InMemoryDocumentStore()
_rag_pipeline = None


def index_documents() -> int:
    """Load, clean, split, embed, and store all PDF/TXT files in backend/docs/."""
    if not DOCS_DIR.exists():
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Created {DOCS_DIR}. Add your PDF/TXT files and run again.")
        return 0

    pdf_files = list(DOCS_DIR.glob("*.pdf"))
    txt_files = list(DOCS_DIR.glob("*.txt"))

    if not pdf_files and not txt_files:
        print(f"No PDF or TXT files found in {DOCS_DIR}.")
        return 0

    docs = []

    if pdf_files:
        pdf_converter = PyPDFToDocument()
        pdf_result = pdf_converter.run(sources=[str(p) for p in pdf_files])
        for d in pdf_result["documents"]:
            d.meta["source"] = Path(d.meta.get("file_path", "unknown.pdf")).name
            docs.append(d)

    if txt_files:
        txt_converter = TextFileToDocument()
        txt_result = txt_converter.run(sources=[str(p) for p in txt_files])
        for d in txt_result["documents"]:
            d.meta["source"] = Path(d.meta.get("file_path", "unknown.txt")).name
            docs.append(d)

    cleaner = DocumentCleaner()
    splitter = DocumentSplitter(split_by="word", split_length=250, split_overlap=50)
    embedder = SentenceTransformersDocumentEmbedder(model=EMBEDDING_MODEL)
    embedder.warm_up()

    cleaned = cleaner.run(documents=docs)["documents"]
    chunks = splitter.run(documents=cleaned)["documents"]
    embedded = embedder.run(documents=chunks)["documents"]

    document_store.write_documents(embedded)
    print(f"Indexed {len(embedded)} chunks from {len(pdf_files) + len(txt_files)} files.")
    return len(embedded)


def get_rag_pipeline() -> Pipeline:
    """Build and cache the RAG query pipeline."""
    global _rag_pipeline
    if _rag_pipeline is not None:
        return _rag_pipeline

    if document_store.count_documents() == 0:
        index_documents()

    template = [
        ChatMessage.from_system(
            "You are a cybersecurity triage assistant for banking security teams. "
            "Answer the user's question strictly using the provided context documents. "
            "Cite the source filename in square brackets like [nist_800_61r3.pdf]. "
            "If the context does not contain the answer, say so clearly."
        ),
        ChatMessage.from_user(
            "Context:\n"
            "{% for doc in documents %}\n"
            "[{{ doc.meta.source }}]: {{ doc.content }}\n"
            "{% endfor %}\n\n"
            "Question: {{ question }}"
        ),
    ]

    pipeline = Pipeline()
    pipeline.add_component(
        "text_embedder", SentenceTransformersTextEmbedder(model=EMBEDDING_MODEL)
    )
    pipeline.add_component(
        "retriever", InMemoryEmbeddingRetriever(document_store=document_store, top_k=4)
    )
    pipeline.add_component("prompt_builder", ChatPromptBuilder(template=template))
    pipeline.add_component(
        "llm", GoogleGenAIChatGenerator(model="gemini-3.5-flash-lite")
    )

    pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
    pipeline.connect("retriever.documents", "prompt_builder.documents")
    pipeline.connect("prompt_builder.prompt", "llm.messages")

    _rag_pipeline = pipeline
    return _rag_pipeline


def ask_rag(question: str) -> Dict[str, Any]:
    """Query the RAG pipeline and return the answer plus cited sources."""
    pipeline = get_rag_pipeline()
    result = pipeline.run(
        {
            "text_embedder": {"text": question},
            "prompt_builder": {"question": question},
        },
        include_outputs_from={"retriever"},
    )

    answer = result["llm"]["replies"][0].text
    retrieved_docs = result["retriever"]["documents"]
    sources: List[str] = sorted(
        {doc.meta.get("source", "unknown") for doc in retrieved_docs}
    )

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }


if __name__ == "__main__":
    count = index_documents()
    if count > 0:
        sample_q = "What should a bank do when a phishing incident is detected?"
        print(f"\nTesting RAG with: {sample_q}\n")
        res = ask_rag(sample_q)
        print("Answer:\n", res["answer"])
        print("\nSources:", res["sources"])