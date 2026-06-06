# 🤖 RAG Document Q&A Pipeline

> Ask questions about any document and get precise AI-generated answers — no manual searching needed.

Built with **LangChain**, **Google Gemini**, **ChromaDB**, **Pinecone**, and **LlamaIndex** across three different implementations.

---

## 📌 What This Project Does

Upload a document (text file or PDF), ask a question in plain English, and the system:
1. Breaks the document into chunks
2. Converts chunks into vector embeddings
3. Finds the most relevant sections for your question
4. Passes them to an LLM (Gemini / Groq) to generate a precise answer

**Example:**
```
Question: "What did the president say about Ketanji Brown Jackson?"
→ AI reads the document, finds the relevant section, returns a concise answer
```

---

## 📂 Notebooks

This repo contains **3 implementations** of RAG using different stacks:

| Notebook | Stack | Vector DB | LLM |
|---|---|---|---|
| `6_RAG_Model_with_GeminiAI_ChromaDB.ipynb` | LangChain | ChromaDB | Google Gemini |
| `RAG_GEMINI_PINECONE_PDF.ipynb` | LangChain | Pinecone | Google Gemini |
| `RAG_with_Llama_Index_Groq.ipynb` | LlamaIndex | FAISS | Groq (Llama) |

---

## 🏗️ Architecture

```
User Question
     │
     ▼
Multi-Query Retriever  ←── generates 3–5 query variants for better recall
     │
     ▼
Vector Database (ChromaDB / Pinecone / FAISS)
     │  retrieves top-k most relevant chunks
     ▼
Prompt Template  ←── safety filters + context injection
     │
     ▼
LLM (Gemini / Groq)
     │
     ▼
Final Answer + Source Documents
```

---

## ⚙️ Tech Stack

- **LangChain** — pipeline orchestration, chains, retrievers
- **LlamaIndex** — alternative RAG framework with node parsing
- **Google Gemini API** — embeddings (`embedding-001`) + chat model (`gemini-2.0-flash`)
- **ChromaDB** — local vector store
- **Pinecone** — cloud-hosted vector store
- **FAISS** — fast local vector search (CPU)
- **HuggingFace Embeddings** — open-source embedding model
- **Groq** — fast LLM inference for Llama models

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/sravyakirthana/rag-document-qa-pipeline.git
cd rag-document-qa-pipeline
```

### 2. Install dependencies
```bash
pip install langchain langchain-community langchain-google-genai
pip install chromadb pinecone-client pypdf python-dotenv
pip install llama-index llama-index-llms-groq faiss-cpu
```

### 3. Set up API keys

Create a `.env` file in the root folder:
```
GEMINI_API_KEY=your_gemini_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

> 🔑 Get your Gemini API key at [aistudio.google.com](https://aistudio.google.com)

### 4. Open any notebook in Jupyter or Google Colab and run all cells

---

## 🔑 Key Concepts Implemented

- **Chunking** — `RecursiveCharacterTextSplitter` with configurable chunk size and overlap
- **Vector Embeddings** — converting text to numerical vectors for semantic search
- **Multi-Query Retrieval** — generates multiple query variants to improve context recall
- **Safety Filters** — custom prompt templates with content safety guidelines
- **RetrievalQA Chain** — end-to-end pipeline from question to answer with source attribution

---

## 📁 Project Structure

```
rag-document-qa-pipeline/
│
├── 6_RAG_Model_with_GeminiAI_ChromaDB.ipynb   # LangChain + ChromaDB + Gemini
├── RAG_GEMINI_PINECONE_PDF.ipynb               # LangChain + Pinecone + Gemini (PDF input)
├── RAG_with_Llama_Index_Groq.ipynb             # LlamaIndex + FAISS + Groq
├── .env.example                                # Template for API keys
└── README.md
```

---

## 🧠 What I Learned

- How RAG solves the LLM "hallucination" problem by grounding answers in real documents
- Trade-offs between vector databases: ChromaDB (local/free) vs Pinecone (scalable/cloud) vs FAISS (fast/offline)
- How multi-query retrieval improves answer quality compared to single-query retrieval
- Prompt engineering for safety and structured LLM responses

---

## 👩‍💻 Author

**Nagula Likith Raj**
- 🔗 [LinkedIn](https://www.linkedin.com/in/sravya-kirthana-9890511a6/)
- 📧 sravyakirthana@gmail.com
- 🌐 [Portfolio](https://sravyakirthana.github.io)
