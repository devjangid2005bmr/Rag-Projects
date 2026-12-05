from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

docs = [
    # --- Topic 1: Programming & AI ---
    Document(
        page_content=(
            "Python is a versatile programming language widely used for machine"
            " learning, web development, and data analysis."
        ),
        metadata={"category": "tech", "difficulty": "beginner", "id": 1},
    )]

import os

embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001"
  
)

vectorstore= Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="chroma.db"
)

result=vectorstore.similarity_search('what is ai')