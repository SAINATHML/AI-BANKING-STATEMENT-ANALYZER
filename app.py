import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def run_banking_rag(file_path, api_key):
    os.environ["GOOGLE_API_KEY"] = api_key

    # Load and Split
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
    splits = text_splitter.split_documents(docs)

    # Embeddings
    hf_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    vector_db = Chroma.from_documents(documents=splits, embedding=hf_embeddings)

    # LLM & RAG Chain
    llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", temperature=0)
    retriever = vector_db.as_retriever(search_kwargs={"k": 20})

    template = """You are a Financial AI. Use the context to answer.
    Context: {context}
    Question: {question}
    Answer:"""

    prompt = ChatPromptTemplate.from_template(template)
    rag_chain = (
        {"context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)),
         "question": RunnablePassthrough()}
        | prompt | llm | StrOutputParser()
    )

    return rag_chain

if __name__ == "__main__":
    # Example usage
    print("Banking RAG Script Ready.")
