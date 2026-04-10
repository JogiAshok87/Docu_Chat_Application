from langchain_community import document_loaders
from langchain_community.document_loaders import PyPDFLoader  
from langchain_text_splitters import RecursiveCharacterTextSplitter   
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_chroma import Chroma 
from langchain.chat_models import init_chat_model
import os
from dotenv import load_dotenv

load_dotenv()   
api_key = os.getenv("GEMINI_API_KEY")   


file_path = "data/all-you-need-Paper.pdf"
loader = PyPDFLoader(file_path)

docs = loader.load()


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
   
)

all_splits = text_splitter.split_documents(docs)    
# print(len(all_splits))

# print(len(docs))
# print(docs[0])

embedding_model = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-mpnet-base-v2"
)

vector_store = Chroma(
    collection_name = "research_collection",
    embedding_function=embedding_model,
    persist_directory="./data/vector_store"
)

docment_ids = vector_store.add_documents(documents= all_splits)

sample = vector_store.get(limit=1, include=["embeddings", "documents"])

def retrieve_context(query:str, k:int=2):
    retrieved_docs = vector_store.similarity_search(query, k=k)
    
    docs_content = ""
    for docs in retrieved_docs:
        docs_content += f"Source: {docs.metadata}\n"
        docs_content += f"Content: {docs.page_content}\n "

    return docs_content, retrieved_docs


model = init_chat_model(
    model="gemini-2.5-flash",
    model_provider="google_genai",
    api_key=api_key,
    # temperature=0.1,
    # max_tokens=1000,
    )

def docu_chat(user_query):
  context, source_docs = retrieve_context(user_query, k=2)
  system_message = f"""You are a helpful chatbot.
                     Use only the following pieces of context to answer the 
                     question. Don't makeup any new information: {context} """

  messages = [
    {"role": "system", "content": system_message},
    {"role": "user", "content": user_query}
  ]
  response = model.invoke(messages)
  return {
  "answer": response.content,
  "source_documents": source_docs,
  "context_used": context
}
result = docu_chat( "Explain what is the use of decoders in transformers?")
print(result)
print(result["answer"])
    

# print(retrieve_context("What is the main topic of this paper?") )