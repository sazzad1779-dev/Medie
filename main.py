## Logging module
from src.logging_config import setup_logging
logger = setup_logging(__name__)
## dependencies
from src.controller import Controller
from src.langchain_utils import LangchainController
from src.vectordb_utils import VectorDBController
## load environment
from dotenv import load_dotenv
load_dotenv()


ctrl = Controller()
langcntrl = LangchainController(ctrl)
if langcntrl.init_embed_model():
    logger.info("initialized embed model")
    
dbcntrl = VectorDBController(ctrl)
dbcntrl.init_vector_db()








