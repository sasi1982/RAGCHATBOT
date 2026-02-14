import streamlit as st
from PyPDF2 import PdfReader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Create LLM
llm = ChatOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    model="gpt-4o-mini",
    temperature=0.2
)

# Create embeddings
embeddings = OpenAIEmbeddings()

# Streamlit UI
st.title("📄 LifeShield Chatbot: Getting your queries answered")

uploaded_files = st.file_uploader(
    "Upload up to 6 PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    if len(uploaded_files) > 6:
        st.error("Please upload no more than 6 PDF files.")
    else:
        raw_text = ""

        # Read all PDFs
        for uploaded_file in uploaded_files:
            try:
                pdf_reader = PdfReader(uploaded_file)
                for page in pdf_reader.pages:
                    text = page.extract_text()
                    if text:
                        raw_text += "\n" + text
            except Exception as e:
                st.error(f"Error reading {uploaded_file.name}: {str(e)}")

        if not raw_text.strip():
            st.error(
                "Could not extract any text from the uploaded PDFs.\n\n"
                "They may be scanned image PDFs. Please use text-based PDFs or run OCR first."
            )
        else:
            # Split text into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = text_splitter.split_text(raw_text)

            if not chunks:
                st.error("No text chunks found. Nothing to embed.")
            else:
                st.success(f"Loaded {len(uploaded_files)} PDFs! Split into {len(chunks)} chunks.")

                # Build vector store
                vector_store = FAISS.from_texts(chunks, embedding=embeddings)

                # Build retriever
                retriever = vector_store.as_retriever()

                # Prompt template
                prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the following context:

{context}

Question: {question}
""")

                # Build RAG chain
                rag_chain = (
                    {"context": retriever, "question": RunnablePassthrough()}
                    | prompt
                    | llm
                    | StrOutputParser()
                )

                # Ask question
                query = st.text_input("Ask a question about your PDFs:")

                if query:
                    with st.spinner("Thinking..."):
                        answer = rag_chain.invoke(query)

                    st.subheader("Answer")
                    st.write(answer)
