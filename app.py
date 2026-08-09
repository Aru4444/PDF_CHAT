import os

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ============================================================
# CHECK API KEY
# ============================================================

if not GROQ_API_KEY:
    st.error("Groq API key not found. Please check your .env file.")
    st.stop()


# ============================================================
# PAGE CONFIGURATION
# ============================================================


st.set_page_config(
    page_title="Chat With Your Documents",
    page_icon="📑",
    layout="centered"
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F0F8F1;
    }
    </style>
    """,
    unsafe_allow_html=True
)

#st.title("📑 Chat With Your Documents")


st.markdown(
    """
    <h1 style='
        text-align: center;
        font-family: Georgia, serif;
        font-size: 42px;
        font-weight: bold;
    '>
    📚 Chat With Your PDFs
    </h1>
    """,
    unsafe_allow_html=True
)


st.write("Upload a PDF and ask questions about its content.")








# ============================================================
# CREATE UPLOAD DIRECTORY
# ============================================================

working_dir = os.path.dirname(os.path.abspath(__file__))

upload_dir = os.path.join(working_dir, "uploads")

os.makedirs(upload_dir, exist_ok=True)


# ============================================================
# LOAD PDF
# ============================================================

def load_document(file_path):
    """
    Load a PDF and convert it into LangChain documents.
    """

    loader = PyPDFLoader(file_path)

    documents = loader.load()

    return documents


# ============================================================
# CREATE VECTOR STORE
# ============================================================

def create_vectorstore(documents):
    """
    Split documents into chunks,
    create embeddings,
    and store them in FAISS.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    document_chunks = text_splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(
        document_chunks,
        embeddings
    )

    return vectorstore


# ============================================================
# CREATE RAG CONVERSATION CHAIN
# ============================================================

def create_conversation_chain(vectorstore):
    """
    Create the retriever + Groq LLM + conversational RAG chain.
    """

    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model="llama-3.1-8b-instant",
        temperature=0
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True
    )

    return conversation_chain


# ============================================================
# INITIALIZE SESSION STATE
# ============================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "conversation_chain" not in st.session_state:
    st.session_state.conversation_chain = None


# ============================================================
# PDF UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "📤 Upload your PDF",
    type=["pdf"]
)


# ============================================================
# PROCESS PDF
# ============================================================

if uploaded_file is not None:

    file_path = os.path.join(
        upload_dir,
        uploaded_file.name
    )

    # Save uploaded PDF
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success(f"Uploaded: {uploaded_file.name}")

    # Process PDF only once
    if st.session_state.conversation_chain is None:

        with st.spinner("Processing PDF..."):

            # Step 1: Load PDF
            documents = load_document(file_path)

            # Step 2: Create vector store
            vectorstore = create_vectorstore(documents)

            # Step 3: Create RAG chain
            st.session_state.conversation_chain = (
                create_conversation_chain(vectorstore)
            )

        st.success("✅ PDF processed successfully!")

        st.info(
            "You can now ask questions about your document."
        )


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ============================================================
# CHAT INPUT
# ============================================================

user_input = st.chat_input(
    "Ask a question about your PDF..."
)


# ============================================================
# PROCESS USER QUESTION
# ============================================================

if user_input:

    # Check whether PDF has been uploaded
    if st.session_state.conversation_chain is None:

        st.warning(
            "Please upload and process a PDF before asking questions."
        )

        st.stop()

    # Display user message
    with st.chat_message("user"):

        st.markdown(user_input)

    # Store user message
    st.session_state.chat_history.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    # Generate response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            response = (
                st.session_state.conversation_chain.invoke(
                    {
                        "question": user_input
                    }
                )
            )

            answer = response["answer"]

        st.markdown(answer)

    # Store assistant response
    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": answer
        }
    )