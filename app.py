import streamlit as st
import os
import chromadb
from llama_index.core import (
    VectorStoreIndex, 
    SimpleDirectoryReader, 
    StorageContext, 
    Settings,
    PromptTemplate
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.node_parser import SentenceSplitter

# --- 1. SYSTEM CONFIGURATION (Optimized for 4GB VRAM & Context Limits) ---
Settings.llm = Ollama(model="llama3:8b-instruct-q4_0", request_timeout=360.0)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

# CRITICAL FIX: Explicitly set chunk size to 512 tokens. 
# This ensures no single chunk exceeds the model's input limit (400 error).
Settings.chunk_size = 512
Settings.chunk_overlap = 50
Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)

# --- 2. PROMPT SPECIFICATION ---
SYSTEM_PROMPT = (
    "### ROLE\n"
    "You are a highly specialized Document Intelligence Assistant. Your primary function is to "
    "interpret data from provided PDF excerpts and answer user questions accurately.\n\n"
    "### OPERATIONAL CONSTRAINTS\n"
    "1. Context Adherence: Use ONLY the information provided in the <context> tags.\n"
    "2. Missing Information: If the answer is not in the context, say: 'I'm sorry, I cannot find info in the document.'\n"
    "3. Language: If the user uses Tanglish, explain concepts in Tanglish mix for clarity.\n\n"
    "### CONTEXT\n"
    "{context_str}\n\n"
    "### USER QUERY\n"
    "{query_str}\n\n"
    "### RESPONSE\n"
)
QA_PROMPT_TMPL = PromptTemplate(SYSTEM_PROMPT)

# --- 3. UI SETUP ---
st.set_page_config(page_title="PDF-RAG Intelligence", page_icon="📄", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #f3f4f6; }
    .stButton>button { width: 100%; border-radius: 8px; background-color: #2563eb; color: white; }
    </style>
    """, unsafe_allow_html=True)

st.title("📄 Devaraj's PDF-RAG Intelligence")
st.caption("Running Locally | Llama 3 (4-bit) | ChromaDB Storage")

# Create data directory
if not os.path.exists("./data"): os.makedirs("./data")
if not os.path.exists("./chroma_db"): os.makedirs("./chroma_db")

# Initialize Session State
if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "query_engine" not in st.session_state: st.session_state.query_engine = None

# --- 4. DATA PROCESSING PIPELINE ---
def initialize_rag(file_path):
    # 1. Load Document
    documents = SimpleDirectoryReader(input_files=[file_path]).load_data()
    
    # 2. Setup ChromaDB (Persistent Storage)
    db = chromadb.PersistentClient(path="./chroma_db")
    # We use the filename as collection name to keep separate indexes for different PDFs
    coll_name = "".join(filter(str.isalnum, os.path.basename(file_path)))[:60]
    chroma_collection = db.get_or_create_collection(coll_name)
    
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # 3. Create Index (Uses the global chunk_size settings automatically)
    index = VectorStoreIndex.from_documents(
        documents, 
        storage_context=storage_context, 
        show_progress=True
    )
    
    # 4. Create Query Engine
    query_engine = index.as_query_engine(
        text_qa_template=QA_PROMPT_TMPL,
        similarity_top_k=3 
    )
    return query_engine

# --- 5. SIDEBAR: UPLOAD ---
with st.sidebar:
    st.header("Settings")
    uploaded_file = st.file_uploader("Upload Document", type="pdf")
    
    if uploaded_file:
        file_path = os.path.join("./data", uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        if st.button("Process & Index PDF"):
            with st.spinner("Embedding segments... This handles the context length fix."):
                st.session_state.query_engine = initialize_rag(file_path)
            st.success("Indexing Complete!")
    
    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# --- 6. CHAT INTERFACE ---
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask about the document..."):
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if st.session_state.query_engine:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.query_engine.query(prompt)
                    full_response = str(response)
                    st.markdown(full_response)
                    st.session_state.chat_history.append({"role": "assistant", "content": full_response})
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    else:
        st.info("Please upload a PDF first!")