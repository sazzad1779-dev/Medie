from pydantic import BaseModel, Field
from typing import List , Optional
from enum import Enum
from datetime import datetime

class ModelName(str, Enum):
    GPT4_O = "gpt-4o"
    GPT4_O_MINI = "gpt-4o-mini"
    GEMINI="gemini-2.0-flash"
class ProductMetadata(BaseModel):
    image_url: str
    name: str
    price: float
    slug: str


class ProductEntry(BaseModel):
    similarity_score: float
    metadata: ProductMetadata


class Metadata(BaseModel):
    products: List[ProductEntry]
    show_product_card: bool




class QueryInput(BaseModel):
    question: str
    session_id: str = Field(default=None)
    model: ModelName = Field(default=ModelName.GEMINI)

# class QueryResponse(BaseModel):
#     answer: str
#     session_id: str
#     model: ModelName
    
class QueryResponse(BaseModel):
    answer: str
    session_id: str
    model: ModelName
    metadata: Optional[Metadata] = None

class DocumentInfo(BaseModel):
    id: int
    filename: str
    upload_timestamp: datetime

class DeleteFileRequest(BaseModel):
    file_id: int