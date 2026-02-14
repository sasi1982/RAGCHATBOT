import streamlit as st
from PyPDF2 import PdfReader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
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
        documents = []

        # Read all PDFs with metadata (filename + page number)
        for uploaded_file in uploaded_files:
            try:
                pdf_reader = PdfReader(uploaded_file)
                for page_num, page in enumerate(pdf_reader.pages, start=1):
                    text = page.extract_text()
                    if text and text.strip():
                        documents.append(
                            Document(
                                page_content=text,
                                metadata={
                                    "source": uploaded_file.name,
                                    "page": page_num
                                }
                            )
                        )
            except Exception as e:
                st.error(f"Error reading {uploaded_file.name}: {str(e)}")

        if not documents:
            st.error(
                "Could not extract any text from the uploaded PDFs.\n\n"
                "They may be scanned image PDFs. Please use text-based PDFs or run OCR first."
            )
        else:
            # Split documents into chunks (metadata is preserved)
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = text_splitter.split_documents(documents)

            if not chunks:
                st.error("No text chunks found. Nothing to embed.")
            else:
                st.success(f"Loaded {len(uploaded_files)} PDFs! Split into {len(chunks)} chunks.")

                # Build vector store from documents (keeps metadata)
                vector_store = FAISS.from_documents(chunks, embedding=embeddings)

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
                        source_docs = retriever.invoke(query)

                    st.subheader("Answer")
                    st.write(answer)

                    # Show sources (metadata)
                    st.subheader("Sources")
                    for d in source_docs:
                        st.write(f"📄 File: {d.metadata['source']} | Page: {d.metadata['page']}")
