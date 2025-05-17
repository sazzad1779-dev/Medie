## Logging module
from src.logging_config import setup_logging
logger = setup_logging(__name__)
## dependencies
from langchain.chat_models import init_chat_model
from langchain_core.messages import trim_messages
from langchain.prompts import ChatPromptTemplate,MessagesPlaceholder
import os
from src.prompts import system_message

class LangchainController:
    def __init__(self,controller):
        self.controller = controller
    def init_chat_model(self):
        try:
            if os.environ.get("HF_ENABLE"):
                from langchain_community.llms import VLLM
                self.controller.chat_model = VLLM(
                    model=os.environ.get("HF_MODEL_NAME"),#"Qwen/Qwen2.5-0.5B-Instruct",
                    trust_remote_code=True,  # mandatory for hf models
                    max_new_tokens=128,
                    top_k=40,
                    top_p=0.95,
                    temperature=0.8,
                    gpu_memory_utilization=0.4 
                )
            else:
                self.controller.chat_model = init_chat_model(model=os.environ.get("MODEL_NAME"),provider=os.environ.get("MODEL_PROVIDER"))
        except Exception as e:
            logger.error(f"Error initializing chat model: {e}")
            return False
        logger.info("Successfully initialized chat model.")
        return True
            
    def init_embed_model(self):
        try:
            from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
            self.controller.embed_model = GoogleGenerativeAIEmbeddings(model=os.environ.get("EMBED_MODEL_NAME"))
            embed_model_type = os.environ.get("EMBED_MODEL_TYPE")
            if embed_model_type=="openai":
                from langchain_openai import OpenAIEmbeddings
                self.controller.embed_model = OpenAIEmbeddings()
            elif embed_model_type=="gemini":
                from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
                self.controller.embed_model = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")#"models/gemini-embedding-exp-03-07",) #	 #models/text-embedding-004
            elif embed_model_type=="jina":
                from langchain_community.embeddings import JinaEmbeddings
                self.controller.embed_model = JinaEmbeddings(model_name="jina-embeddings-v3",jina_api_key=os.environ.get("JINA_API_KEY"))
            else:
                from langchain_huggingface import HuggingFaceEmbeddings
                self.controller.embed_model = HuggingFaceEmbeddings(model_name="paraphrase-MiniLM-L6-v2")# all-MiniLM-L6-v2
        except Exception as e:
            logger.error(f"Error initializing embed model: {e}")
            return False
        logger.info("Successfully initialized embed model.")
        return True
            
    def init_message_trimmer(self):
        self.controller.trimmer = trim_messages(
            max_tokens=4,#65,
            strategy = "last",
            # token_counter = count_tokens_approximately,#llm, it is taking time
            token_counter=len,
            include_system = True,
            allow_partial=False,
            start_on= "human",
            end_on=("human", "tool"),
            )
    
    def init_prompt_template(self):
        self.controller.prompt_template=ChatPromptTemplate.from_messages(
            [
                ("system",system_message),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )
    def init_response_chache(self,method:str="in_memory"):
        try:
            from langchain_core.globals import set_llm_cache
            if method=="sqlite":
                from langchain_community.cache import SQLiteCache
                cache=SQLiteCache(database_path=".response_cache.db")
            elif method=="redis_semantic":
                from langchain_community.cache import RedisSemanticCache
                cache = RedisSemanticCache(
                redis_url="redis://localhost:6379",
                embedding=self.controller.embedding_model)
            else:
                from langchain_core.caches import InMemoryCache
                cache =InMemoryCache()
            set_llm_cache(cache)
        except Exception as e:
            logger.error(f"Error initializing response cache: {e}")
            return False
        logger.info("init response cache successfully.")
        return True
    
    def init_embedding_chache(self,method:str="local"):
        from langchain.embeddings import CacheBackedEmbeddings
        if method=="local":
            from langchain.storage import LocalFileStore
            underlying_embeddings = self.controller.embedding_model
            store = LocalFileStore("./cache/")
            self.controller.cached_embedder = CacheBackedEmbeddings.from_bytes_store(
                underlying_embeddings, store, namespace=underlying_embeddings.model
            )
        else:
            from langchain.storage import InMemoryByteStore
            store = InMemoryByteStore()
            self.controller.cached_embedder = CacheBackedEmbeddings.from_bytes_store(
                self.controller.embedding_model, store, namespace=self.embedding_model.model)
    