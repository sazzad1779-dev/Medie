## Logging module
from src.logging_config import setup_logging
logger = setup_logging(__name__)
## dependencies
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredHTMLLoader, JSONLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List
from langchain_core.documents import Document
import os
class VectorDBController:
    def __init__(self,controller):
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, length_function=len)
        self.controller = controller
        self.db_type=os.environ.get("VECTOR_DB_NAME","chromadb")
        
    def init_vector_db(self,db:str="chromadb"):
        if self.db_type=="chromadb":
            try:
                from langchain_chroma import Chroma
                CHROMA_DB_DIR = self.controller.get_path("chromadb")
                self.controller.vectorstore = Chroma(persist_directory=CHROMA_DB_DIR, embedding_function=self.controller.embed_model,collection_name="documents")
            except Exception as e:
                logger.error(f"Error ChromaDB: {e}") 
                return False         
            logger.info("init ChromaDB successfully.")
            return True
        
        if self.db_type=="milvus":
            try:
                from langchain_milvus import Milvus
                self.controller.vectorstore = Milvus.from_documents(
                    embedding=self.controller.embed_model,
                    connection_args={
                        "uri": "./milvus_demo.db",
                    },
                    drop_old=True,  # Drop the old Milvus collection if it exists
                )
            except Exception as e:
                logger.error(f"Error Milvus: {e}") 
                return False         
            logger.info("init Milvus successfully.")
            return True
        if self.db_type=="mongodb":
            try:
                from langchain_mongodb import MongoDBAtlasVectorSearch
                from pymongo import MongoClient
                mongo_connection = os.environ.get("MONGODB_URL","")
                if mongo_connection:
                    import certifi
                    certifi_path = certifi.where()
                    mongo_connection=mongo_connection+f"&tls=true&tlsCAFile={certifi_path}"
                    client = MongoClient(mongo_connection)
                    MONGODB_COLLECTION = client[os.environ.get("MONGODB_DB")][os.environ.get("MONGO_COLLECTION")]
                else:
                    logger.error("MongoDB url is not found")
                    return 0
                if client.admin.command('ping')["ok"]:
                    self.controller.vectorstore = MongoDBAtlasVectorSearch(
                        collection=MONGODB_COLLECTION,
                        embedding=self.controller.embed_model,
                        index_name="vector_index",
                    )
            except Exception as e:
                logger.error(f"Error Mongodb: {e}") 
                return False         
            logger.info("init Mongodb successfully.")
            return True
        #ensemble https://python.langchain.com/docs/concepts/retrievers/
        # hybride https://python.langchain.com/docs/integrations/retrievers/pinecone_hybrid_search/
            
    def load_and_split_document(self,file_path: str) -> List[Document]:
        if file_path.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
        elif file_path.endswith('.docx'):
            loader = Docx2txtLoader(file_path)
        elif file_path.endswith('.html'):
            loader = UnstructuredHTMLLoader(file_path)
        elif file_path.endswith('.json'):
            loader = JSONLoader(file_path,jq_schema=".",text_content=False,)
        else:
            raise ValueError(f"Unsupported file type: {file_path}")
        documents = loader.load()
        return self.text_splitter.split_documents(documents)
    
    def index_document_to_vectordb(self,file_path: str, file_id: int) -> bool:
        try:
            splits = self.load_and_split_document(file_path)
            # Add metadata to each split
            for split in splits:
                split.metadata['file_id'] = file_id
            self.controller.vectorstore.add_documents(splits)#,ids= ids)
            return True
        except Exception as e:
            logger.error(f"Error indexing document: {e}")
            return False
    
    


    def delete_doc_from_vectordb(self,file_id: int):
        try:
            if self.db_type=="mongodb":
                # Directly call delete_many on the raw collection
                result = self.controller.vectorstore.collection.delete_many({"file_id": file_id})
                logger.info(f"Deleted {result.deleted_count} documents with file_id {file_id}")
                return True
            if self.db_type =="chromadb":
                docs = self.controller.vectorstore.get(where={"file_id": file_id})
                logger.info(f"Found {len(docs['ids'])} document chunks for file_id {file_id}")
                
                self.controller.vectorstore._collection.delete(where={"file_id": file_id})
                logger.info(f"Deleted all documents with file_id {file_id}")
                return True
        except Exception as e:
            logger.error(f"Error deleting document with file_id {file_id} from {self.db_type}: {str(e)}")
            return False
    
    def search_vectordb(self, query: str, k: int = 5):
        results = self.controller.vectorstore.similarity_search(query, k=k)
        content_list = [f"* {res.page_content} [{res.metadata}]" for res in results]
        content = "\n".join(content_list)
        return content
    
    def update_doc_in_vectordb(self, file_id: int, new_text: str, new_metadata: dict):
        try:
            # Delete existing docs
            self.controller.vectorstore.collection.delete_many({"file_id": file_id})
            logger.info(f"Deleted existing documents with file_id {file_id} for update")

            # Add updated document
            doc = Document(page_content=new_text, metadata=new_metadata)
            self.controller.vectorstore.add_documents([doc])
            logger.info(f"Reinserted updated document with file_id {file_id}")
            return True
        except Exception as e:
            logger.exception("Error updating document in vector store")
            return False

    
    