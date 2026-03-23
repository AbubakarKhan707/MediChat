from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd
from datasets import load_dataset

df_1 = load_dataset("leowei31/MIMIC_IV_lab_test_individual", split="train").to_pandas()
df_2 = load_dataset("ruslanmv/ai-medical-chatbot", split="train").to_pandas()

embeddings = OllamaEmbeddings(model="nomic-embed-text")

db_location = "./chroma_langchain_db"
add_documents = not os.path.exists(db_location)

documents_1 = []
ids_1 = []
for i, row in df_1.iterrows():
    documents_1.append(Document(page_content=row["input"], metadata={"source": row["target"]}))
    ids_1.append(f"mimic_{i}")

documents_2 = []
ids_2 = []
for i, row in df_2.iterrows():
    documents_2.append(Document(
        page_content=f"Symptoms: {row['Patient']}\nDoctor's Notes: {row['Doctor']}",
        metadata={"query": row["Description"], "patient_notes": row["Patient"], "Doctor": row["Doctor"]}
    ))
    ids_2.append(f"chatbot_{i}")

# Create vector store for each collection
vector_store_1 = Chroma(
    collection_name="mimic_iv_lab_test_individual",
    embedding_function=embeddings,
    persist_directory=db_location,
)

vector_store_2 = Chroma(
    collection_name="ai_medical_chatbot",
    embedding_function=embeddings,
    persist_directory=db_location,
)

# Add documents if not already done
if add_documents:
    vector_store_1.add_documents(documents=documents_1, ids=ids_1)
    vector_store_2.add_documents(documents=documents_2, ids=ids_2)

retriever_1 = vector_store_1.as_retriever(search_kwargs={"k": 3})
retriever_2 = vector_store_2.as_retriever(search_kwargs={"k": 3})