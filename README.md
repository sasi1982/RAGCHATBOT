# 📄 LifeShield RAG PDF Chatbot (with Metadata)

A Streamlit-based **RAG (Retrieval-Augmented Generation)** application that lets users upload up to **6 PDF files** and ask questions about them.  
The app answers questions **only using the uploaded documents** and shows **source metadata (PDF name + page number)** for transparency and trust.

---

## 🚀 Features

- ✅ Upload up to **6 PDFs**
- ✅ Extract text from PDFs
- ✅ Split text into chunks for better search
- ✅ Create embeddings and store them in **FAISS**
- ✅ Ask questions in natural language
- ✅ Get answers **only from your documents**
- ✅ Show **source metadata**:
  - 📄 File name
  - 📄 Page number
- ✅ Simple Streamlit UI

---

## 🧠 What is RAG?

**RAG (Retrieval-Augmented Generation)** means:
1. Your documents are indexed in a vector database.
2. When you ask a question, the app:
   - Retrieves the most relevant chunks from your PDFs
   - Sends them to the AI model as context
3. The AI generates an answer **based only on that context**.

---

## 🗂️ What is Metadata?

For every text chunk, we store metadata like:

```python
{
  "source": "Policy.pdf",
  "page": 5
}
```

This allows the app to:
- Show **where the answer came from**
- Provide **citations**
- Improve **traceability and trust**

---

## 🖼️ Screenshots

> Add screenshots of your app UI here for better understanding.

Example placeholders:

```md
![Upload Screen](screenshots/upload.png)
![Answer with Sources](screenshots/answer_sources.png)
```

Create a folder called `screenshots/` in your repo and add images like:
- `upload.png` – showing PDF upload UI
- `answer_sources.png` – showing answer + sources

---

## 🏗️ Architecture (High Level)

```
PDFs → Text Extraction → Chunking → Embeddings → FAISS Vector Store
                                      ↓
User Question → Retriever → Relevant Chunks → LLM → Answer + Sources
```

---

## 📦 Tech Stack

- Python
- Streamlit
- LangChain
- FAISS
- OpenAI (Embeddings + Chat Model)
- PyPDF2

---

## ⚙️ Installation

```bash
pip install streamlit PyPDF2 langchain langchain-core langchain-community langchain-openai faiss-cpu python-dotenv
```

Create a `.env` file:

```env
OPENAI_API_KEY=your_api_key_here
```

---

## ▶️ Run the App

```bash
streamlit run lifeshieldchatmetadata.py
```

---

## 🧪 How to Use

1. Upload up to **6 PDF files**
2. Ask a question
3. Get:
   - ✅ The answer
   - ✅ The sources (file + page)

---

## 📁 Project Structure

```
.
├── lifeshieldchatmetadata.py
├── README.md
├── .env
└── screenshots/
```

---

## 🚀 Future Improvements

- Persist FAISS index to disk
- Inline citations in answers
- Highlight source text in PDF
- Multi-user support
- API backend

---

## 📜 License

Add your license here (e.g., MIT).
