import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# Load environment variables (for Gemini chat model)
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

# --- Step 1: Load medical dataset ---
def load_medical_text():
    with open("medical_data.txt", "r", encoding="utf-8") as f:
        return f.read()

# --- Step 2: Split text into chunks ---
def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=300)
    return splitter.split_text(text)

# --- Step 3: Create FAISS vector store using local embeddings ---
def create_vector_store(text):
    #  Use the new community version to avoid deprecation warnings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")  # Local free model
    chunks = get_text_chunks(text)
    db = FAISS.from_texts(chunks, embedding=embeddings)
    return db

# --- Step 4: LangChain RAG Chain (uses updated Gemini model) ---
def get_qa_chain():
    prompt_template = """
You are an AI Telemedicine Assistant.
Use only the provided context to answer the user's question clearly and safely.
If information is missing, reply: "Information not available in the context."
Avoid giving exact prescriptions or dosages; only provide general medical guidance.

Context:
{context}

Question:
{question}

Answer:
"""
    #  Use the correct Gemini model name ("gemini-1.5-flash")
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3)

    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(llm, chain_type="stuff", prompt=prompt)
    return chain

# --- Step 5: Handle user queries ---
def answer_query(question, db):
    docs = db.similarity_search(question, k=5)
    chain = get_qa_chain()
    #  Use invoke() instead of deprecated __call__
    response = chain.invoke({"input_documents": docs, "question": question})
    return response["output_text"]

# --- Streamlit UI ---
def main():
    st.set_page_config(page_title="AI Telemedicine Assistant", layout="centered")
    st.title(" AI Telemedicine Assistant")
    st.caption(" Ask health-related questions based on medical knowledge. (No diagnosis provided)")

    # Load medical dataset and create embeddings locally
    with st.spinner("Building medical knowledge base..."):
        med_text = load_medical_text()
        db = create_vector_store(med_text)
    st.success(" Knowledge base ready!")

    # Allow uploading of text health reports (like lab results)
    st.sidebar.header(" Upload Health Reports (optional)")
    uploaded_reports = st.sidebar.file_uploader(
        "Upload one or more text reports (.txt)", type=["txt"], accept_multiple_files=True
    )

    merged_db = db
    if uploaded_reports:
        uploaded_text = ""
        for rpt in uploaded_reports:
            uploaded_text += "\n" + rpt.read().decode("utf-8")
        rpt_db = create_vector_store(uploaded_text)
        merged_db.merge_from(rpt_db)
        st.sidebar.success(" Reports added to context.")

    # User input
    question = st.text_input(" Ask your health-related question:")
    if st.button("Ask AI"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Thinking..."):
                response = answer_query(question, merged_db)
                st.markdown("### 🩺 AI Response:")
                st.write(response)

    st.markdown("---")
    st.markdown(
        " **Disclaimer:** This app provides general medical information and guidance, "
        "not diagnosis or prescriptions. Always consult a doctor for medical advice."
    )

if __name__ == "__main__":
    main()
