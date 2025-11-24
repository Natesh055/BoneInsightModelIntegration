from pydantic import BaseModel

class PredictionResponse(BaseModel):
    prediction: int
    label: str
