# 📚 Chat With Your Documents

A PDF-based **Retrieval-Augmented Generation (RAG)** chatbot built using Python, Streamlit, LangChain, FAISS, Hugging Face embeddings, and Groq.

## 🚀 Features

* 📄 Upload PDF documents
* 🔍 Extract and split PDF text into chunks
* 🧠 Generate embeddings using Hugging Face
* 📦 Store document embeddings in FAISS
* 🔎 Retrieve relevant document chunks using similarity search
* 🤖 Generate answers using Groq Llama
* 💬 Conversational chat interface
* 🌐 Deployable using Streamlit Community Cloud

## 🏗️ Architecture

```text
PDF Upload
    ↓
PyPDFLoader
    ↓
Text Splitting
    ↓
Hugging Face Embeddings
    ↓
FAISS Vector Store
    ↓
Retriever
    ↓
Groq Llama
    ↓
Generated Answer
```

## 🛠️ Technologies Used

* Python
* Streamlit
* LangChain
* PyPDF
* FAISS
* Hugging Face Sentence Transformers
* Groq LLM

## 📁 Project Structure

```text
RAG_PDF_ChatBot/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-pdf-chatbot.git
cd rag-pdf-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Groq API key

Create a `.env` file:

```text
GROQ_API_KEY=your_groq_api_key
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

## 🔐 Security

API keys are stored using environment variables and should never be committed to GitHub.

For Streamlit Community Cloud, add `GROQ_API_KEY` through the application's Secrets settings.

## 🌐 Deployment

The application can be deployed using **Streamlit Community Cloud**.

Connect the GitHub repository, select `app.py` as the main file, and add the `GROQ_API_KEY` as a secret.

## 📌 Future Improvements

* Support multiple PDF documents
* Display retrieved source pages
* Add document management
* Persist FAISS indexes
* Improve UI/UX
* Add authentication
