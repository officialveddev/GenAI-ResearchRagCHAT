# Research RagChat: AI Research Paper Chatbot

Research RagChat is a **local, PDF-based Retrieval-Augmented Generation (RAG) chatbot** built with **Ollama, LangChain, and FAISS**. It helps students and researchers explore academic papers by asking natural-language questions, requesting explanations, and reviewing relevant passages from a paper.

The project runs in a **Jupyter Notebook (`.ipynb`)** and uses locally hosted models instead of the OpenAI API. No OpenAI API key is required.

## Problem Statement

Research papers can be lengthy and technically dense. Finding relevant sections, understanding methodologies, and connecting concepts often requires significant manual effort. Research RagChat makes this process more accessible by retrieving relevant text from a PDF and using a local language model to generate contextual answers.

## Objectives

1. **Research understanding and insight extraction:** Answer questions, explain concepts, and summarize information found in a research paper.
2. **Interactive research assistance:** Support follow-up questions using conversation history, helping users investigate methods, findings, and terminology.
3. **Local AI workflow:** Use Ollama for both language generation and embeddings without sending prompts to the OpenAI API.

## Tech Stack

| Component | Technology | Purpose |
| --- | --- | --- |
| Notebook | Jupyter Notebook (`.ipynb`) | Interactive execution |
| Local LLM server | Ollama | Host local AI models |
| Language model | `llama3.2` | Generate answers |
| Embedding model | `nomic-embed-text` | Convert text to vectors |
| PDF loader | `PyPDFLoader` | Extract text and page metadata |
| Text splitter | `RecursiveCharacterTextSplitter` | Split PDF text into overlapping chunks |
| Vector database | FAISS | Similarity search over chunks |
| RAG framework | LangChain | Connect retrieval, prompting, and generation |
| Conversation chain | `ConversationalRetrievalChain` (`langchain-classic`) | Handle context-aware follow-up questions |

## How It Works

1. **Load PDF:** `PyPDFLoader` reads `RAGPaper.pdf` and extracts text page by page.
2. **Split text:** `RecursiveCharacterTextSplitter` creates chunks of 1,000 characters with 200-character overlap.
3. **Generate embeddings:** Ollama's `nomic-embed-text` model embeds each chunk.
4. **Index with FAISS:** FAISS stores vectors and enables semantic similarity search.
5. **Retrieve context:** For each question, the retriever selects the four most relevant chunks (`k=4`).
6. **Generate answer:** Ollama's `llama3.2` uses retrieved context to answer the question.
7. **Maintain conversation:** The notebook stores question-answer pairs so follow-up questions can be reformulated using prior context.
8. **Inspect sources:** Returned source documents include text and PDF page metadata.

## Architecture

```text
Research paper (RAGPaper.pdf)
        |
        v
PyPDFLoader
        |
        v
RecursiveCharacterTextSplitter
(chunk_size=1000, chunk_overlap=200)
        |
        v
OllamaEmbeddings (nomic-embed-text)
        |
        v
FAISS vector index
        |
        +---------------------------+
                                    |
User question --------------------> Retriever (top 4 chunks)
        |                           |
        v                           v
Conversation history ------> ConversationalRetrievalChain
                                    |
                                    v
                           OllamaLLM (llama3.2)
                                    |
                                    v
                        Answer + source documents
```

## Prerequisites

- Python and a Jupyter Notebook environment.
- [Ollama](https://ollama.com/) installed and running on the machine hosting the models.
- Sufficient memory and disk space for the downloaded models.
- A text-based research paper saved as `RAGPaper.pdf` (or an updated path in the notebook).

> **Environment note:** `http://localhost:11434` works when the notebook kernel can reach Ollama on the same machine. For a remote notebook or Google Colab, use an accessible Ollama endpoint instead. A `/content/...` PDF path is specific to Colab; a local notebook can use `RAGPaper.pdf` in its working directory.

## Installation and Setup

### 1. Install and start Ollama

Install Ollama from [ollama.com](https://ollama.com/). In a terminal, download the models:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

Start the Ollama service if it is not already running:

```bash
ollama serve
```

### 2. Install Python dependencies

Run this in a notebook cell:

```python
%pip install -U langchain langchain-classic langchain-community langchain-ollama langchain-text-splitters faiss-cpu pypdf
```

Restart the notebook kernel if required after installation.

### 3. Add your PDF

Place `RAGPaper.pdf` in the notebook's current working directory, or change the file path in the code.

### 4. Run the notebook

Execute the cells in order: initialize Ollama, load the PDF, split documents, create embeddings, build the FAISS index, initialize the conversational retrieval chain, and ask questions.

## Core Implementation

```python
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_core.prompts import PromptTemplate

# Local language model and embeddings
llm = OllamaLLM(
    model="llama3.2",
    base_url="http://localhost:11434",
    temperature=0,
)
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434",
)

# Load and chunk the research paper
documents = PyPDFLoader("RAGPaper.pdf").load()
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
chunks = splitter.split_documents(documents)

# Create a vector index
vector_store = FAISS.from_documents(chunks, embeddings)

# Reformulate follow-up questions using conversation history
condense_prompt = PromptTemplate.from_template(
    """Given the following conversation and a follow up question,
rephrase the follow up question to be a standalone question.

Chat History:
{chat_history}
Follow up Input: {question}
Standalone question:"""
)

qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=vector_store.as_retriever(search_kwargs={"k": 4}),
    condense_question_prompt=condense_prompt,
    return_source_documents=True,
    verbose=False,
)

chat_history = []

def ask_question(question):
    result = qa.invoke({
        "question": question,
        "chat_history": chat_history,
    })
    chat_history.append((question, result["answer"]))
    print(result["answer"])
    return result

result = ask_question("What is Retrieval-Augmented Generation?")
result = ask_question("Explain its use cases in detail.")

for doc in result["source_documents"]:
    page = doc.metadata.get("page")
    print("Page:", page + 1 if isinstance(page, int) else "Unknown")
    print(doc.page_content[:500])
```

> `ConversationalRetrievalChain` is a legacy LangChain interface provided through `langchain-classic`. It is retained here to match the existing notebook implementation.

## Example Questions

- What is Retrieval-Augmented Generation (RAG)?
- Summarize the main contribution of this research paper.
- What methodology does the paper use?
- Explain the limitations discussed by the authors.
- What are the practical applications of the proposed approach?
- Can you explain the previous answer in simpler terms?

## Limitations

- **Grounding:** Answers depend on the contents of the loaded PDF. Questions unrelated to the document may produce unsupported answers.
- **Scanned PDFs:** `PyPDFLoader` may not extract text from image-only PDFs without OCR preprocessing.
- **Local resources:** Model performance and response speed depend on available hardware.
- **Session state:** The example keeps the FAISS index and chat history in memory. They are rebuilt or reset when the notebook kernel restarts unless persistence is added.
- **Answer verification:** Review the returned source documents before relying on an answer for academic work.
- **Interface:** The current implementation is a notebook-based chatbot, not a separate web application or PDF upload interface.

## Troubleshooting

| Issue | Suggested fix |
| --- | --- |
| Cannot connect to Ollama | Confirm Ollama is running and the configured `base_url` is reachable from the notebook kernel. |
| Model not found | Run `ollama pull llama3.2` and `ollama pull nomic-embed-text`. |
| `ModuleNotFoundError` | Install the listed dependencies and restart the notebook kernel. |
| PDF file not found | Verify the notebook working directory and PDF path. |
| Empty or poor PDF extraction | Check whether the PDF contains selectable text; scanned documents may require OCR. |
| Irrelevant answers | Check the source chunks and adjust chunk sizes or retriever `k`. |

## Project Outcome

Research RagChat demonstrates a local RAG workflow for research-paper exploration. It combines PDF text extraction, semantic retrieval, conversational question answering, and source inspection in a reproducible Jupyter Notebook. By replacing OpenAI API calls with Ollama-hosted models, it supports experimentation without requiring an OpenAI API key.

## Future Enhancements

- Support multiple research papers and persistent FAISS indexes.
- Add a Streamlit or Gradio upload-and-chat interface.
- Show clickable page references and document citations.
- Add OCR support for scanned papers.
- Migrate from the legacy conversational chain to newer LangChain retrieval patterns.
