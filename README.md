# 📘 Assignment 2 – Document Q&A with RAG

## 🚀 Overview

This project implements a **Retrieval-Augmented Generation (RAG)** system using:

- LangChain
- ChromaDB (Vector Database)
- Jina AI Embeddings
- Google Gemini LLM

The system loads a PDF document, creates embeddings, stores them in a vector database, and allows users to ask questions that are answered strictly based on the document content.

---

## 🎯 Objective

Build a simple RAG system that:

1. Loads a PDF from the `data/` directory
2. Splits the document into chunks
3. Generates embeddings using Jina AI
4. Stores vectors in ChromaDB
5. Retrieves relevant chunks
6. Uses Gemini to generate grounded answers
7. Accepts CLI input from the user

---

## 📂 Project Structure

```
RAG-ASSIGNMENT/
│
├── data/
│ └── DH-Chapter2.pdf
│
├── chroma_db/
│
├── main.py
├── requirements.txt
├── README.md
└── .env
```

---

## ⚙️ Installation & Setup

### 1️⃣ Install Python 3.11 (Recommended)

Verify version:

python --version

---

### 2️⃣ Create Virtual Environment

python -m venv venv

venv\Scripts\activate

---

### 3️⃣ Install Dependencies

pip install -r requirements.txt

---

### 4️⃣ Create `.env` File

Create a file named `.env`:

GOOGLE_API_KEY=your_gemini_api_key
JINA_API_KEY=your_jina_api_key

---

### 5️⃣ Place PDF File

Place:

DH-Chapter2.pdf

inside the project folder (or `data/` folder if implemented).

---

### 6️⃣ Run the Application

python secure-rag.py

---

## 🧠 How It Works

### 1️⃣ Document Loading
Uses `PyPDFLoader` to load the PDF.

### 2️⃣ Text Splitting
Uses `RecursiveCharacterTextSplitter`:
- chunk_size = 1000
- chunk_overlap = 200

### 3️⃣ Embedding
Uses **Jina AI Embeddings** (`jina-embeddings-v2-base-en`).

### 4️⃣ Vector Storage
Stores embeddings in **ChromaDB** locally.

### 5️⃣ Retrieval
Top 4 relevant chunks retrieved using similarity search.

### 6️⃣ Answer Generation
Uses **Google Gemini (gemini-1.5-flash)** to generate contextual answers.

---

## 🧪 Test Queries Used

What is Crosswalk guards?
What to do if moving through an intersection with a green signal?
What to do when approached by an emergency vehicle?


Results are saved in:

``output/results.txt``

---

## ⭐ Bonus Features Implemented

- Source citation (page numbers)
- CLI interactive mode
- Results saved to file

---

## 📌 Key Technologies

- LangChain
- ChromaDB
- Jina AI
- Google Gemini
- Python 3.11
