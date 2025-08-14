# app/models/schemas.py
from pydantic import BaseModel
from typing import Optional, List

class RecognitionResponse(BaseModel):
    name: str
    score: float
    status: str

class EnrollResponse(BaseModel):
    name: str
    enrolled_images: int
    message: str

class AttendanceEntry(BaseModel):
    name: str
    time: str
