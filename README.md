# chatbot_py_cg
import os
import pdfplumber
import streamlit as st
from dotenv import load_dotenv

# LangChain Imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# --- CONFIGURATION & KEY MANAGEMENT ---
def get_groq_api_key() -> str:
    """Retrieve the GROQ API key safely."""
    # Check Streamlit secrets first, then environment variables
    key = st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
    return key

# --- CACHED RESOURCE GRADERS ---
@st.cache_resource
def load_embedding_model():
    """Load embedding model once and cache it to save memory/time."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# --- HELPER FUNCTIONS ---
def extract_pdf_text(uploaded_file) -> str:
    """Extract text from PDF pages."""
    text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()

def build_vector_store(text, chunk_size, chunk_overlap):
    """Split text and create a searchable FAISS vector database."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_text(text)
    if not chunks:
        return None
    
    embeddings = load_embedding_model()
    # Create FAISS index from the document chunks
    vector_store = FAISS.from_texts(chunks, embeddings)
    return vector_store

def format_docs(docs):
    """Combine retrieved document contents into one string."""
    return "\n\n".join(doc.page_content for doc in docs)

# --- MAIN APP ---
def main():
    st.set_page_config(page_title="Groq PDF Chat", page_icon="🤖")
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
   
    if not api_key:
        st.error("Missing GROQ_API_KEY. Please add it to your environment or secrets.")
        st.stop()

    st.header("📄 My First Chatbot (Groq-powered)")

    # --- SIDEBAR: Document Upload & Settings ---
    with st.sidebar:
        st.title("Settings")
        file = st.file_uploader("Upload a PDF", type="pdf")
        
        with st.expander("🛠️ Advanced Settings"):
            model_choice = st.selectbox("Model", ["llama-3.3-70b-versatile", "mixtral-8x7b-32768", "llama-3.1-8b-instant"])
            temp = st.slider("Temperature", 0.0, 1.0, 0.3)
            c_size = st.slider("Chunk Size", 500, 3000, 1000)
            c_overlap = st.slider("Overlap", 0, 500, 200)

    if not file:
        st.info("Please upload a PDF to begin.")
        return

    # --- PROCESSING ---
    # Extract and Index (Cached based on file name/size to prevent re-processing)
    text = extract_pdf_text(file)
    if not text:
        st.warning("Could not extract text from this PDF.")
        return

    vector_store = build_vector_store(text, c_size, c_overlap)
    retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 4})

    # --- LLM SETUP ---
    llm = ChatGroq(groq_api_key=api_key, model=model_choice, temperature=temp)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Answer based ONLY on the context.\n\nContext:\n{context}"),
        ("human", "{question}")
    ])

    # Construct the RAG Chain
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # --- CHAT UI ---
    st.subheader("Ask a question")
    user_query = st.text_input("What would you like to know?")
    show_context = st.checkbox("Show source chunks")

    if user_query:
        with st.spinner("Analyzing document..."):
            try:
                response = chain.invoke(user_query)
                st.markdown("### Answer")
                st.write(response)

                if show_context:
                    docs = retriever.get_relevant_documents(user_query)
                    for i, d in enumerate(docs):
                        with st.expander(f"Source Chunk {i+1}"):
                            st.text(d.page_content)
            except Exception as e:
                st.error(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
