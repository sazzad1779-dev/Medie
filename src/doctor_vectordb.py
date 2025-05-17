from langchain.text_splitter import RecursiveCharacterTextSplitter
from src.data_preprocess.dataset_normalize import load_json_file, batch_process_doctors
from langchain.schema import Document
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)

class DoctorIndexing():
    def __init__(self, Controller):
        self.controller = Controller
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )

    def prepare_doctor_chunks(self, preprocessed_data: List[Tuple[str, dict]]) -> List[Document]:
        all_chunks = []
        for data in preprocessed_data:
            chunks = self.text_splitter.create_documents(
                [data["text"]],
                metadatas=[data["metadata"]]
            )
            all_chunks.extend(chunks)
        return all_chunks

    def index_doctors(self, file_path: str, file_id: int) -> bool:
        try:
            raw_data = load_json_file(file_path)
            preprocessed_data = batch_process_doctors(raw_data)
            doctor_chunks = self.prepare_doctor_chunks(preprocessed_data)

            for chunk in doctor_chunks:
                chunk.metadata["file_id"] = file_id

            self.controller.vectorstore.add_documents(doctor_chunks)

            logger.info(f"Indexed {len(doctor_chunks)} doctor chunks.")
            return True
        except Exception as e:
            logger.exception("Error indexing doctor profiles")
            return False
