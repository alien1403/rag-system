from langchain.document_loaders import DirectoryLoader
from langcodes.text_splitter import RecursiveCharacterTextSpiller
from langchain.scema import Document
from lanchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
import openai
from dotenv import load_dotenv
import os
import shutil

DATA_PATH = "data/books"
CHROMA_PATH = "chroma"

def load_documents():
  loader = DirectoryLoader(DATA_PATH, glob="*.md")
  documents = loader.load()
  return documents

documents = load_documents()

def split_text(documents):
  text_splitter = RecursiveCharacterTextSpiller(
    chunk_size = 1000,
    chunk_overlap = 500,
    length_function = len,
    add_start_index = True
  )

  chunks = text_splitter.split_documents(documents)
  document = chunks[10]
  print(document.page_content)
  print(document.metadata)
  
  return chunks


def save_to_chroma(chunks):
  if os.path.exists(CHROMA_PATH):
    shutil.rmtree(CHROMA_PATH)
    
  db = Chroma.from_documents(
    chunks,
    OpenAIEmbeddings(),
    persist_directory = CHROMA_PATH
  )
  
  db.persist()
  
  
def main():
  documents = load_documents()
  chunks = split_text(documents=documents)
  save_to_chroma(chunks=chunks)
  
if __name__ == "__main__":
  main()