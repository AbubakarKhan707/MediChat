from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever_1, retriever_2

model = OllamaLLM(model="mistral")

template = """
You are an expert medical assistant. Based on the following patient data and retrieved medical documents, generate a detailed, structured medical report in SOAP format.

Patient Input:
{patient_input}

Relevant Medical Information:
{retrieved_context_1}
{retrieved_context_2}

Please provide the report with these sections:

Subjective:
- Patient's symptoms and complaints

Objective:
- Clinical findings, lab results, and observations

Assessment:
- Possible diagnoses or clinical impressions

Plan:
- Recommended tests, treatments, and next steps

Write clearly and professionally.
"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

def retrieve_and_generate(question):
  
  retrieved_docs_1 = retriever_1.invoke(question)
  retrieved_docs_2 = retriever_2.invoke(question)

  result = chain.invoke({"patient_input": question, "retrieved_context_1": retrieved_docs_1, "retrieved_context_2": retrieved_docs_2})
  return result
