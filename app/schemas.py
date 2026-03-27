"""
Pydantic schema definitions for the Iris classification API.

These models define the request payload for predictions and the structured
response returned by the service.
"""
from pydantic import BaseModel, Field


class IrisInput(BaseModel):
    """
    Input feature vector for an Iris species prediction.

    All measurements are required, must be non-negative, and are expressed in
    centimeters.
    """
    sepal_length: float = Field(..., ge=0)
    sepal_width: float = Field(..., ge=0)
    petal_length: float = Field(..., ge=0)
    petal_width: float = Field(..., ge=0)


class PredictionResponse(BaseModel):
    """
    Prediction output returned by the Iris classifier.

    Contains the predicted species name, its probability in [0, 1], and the
    model version used to generate the prediction.
    """
    species: str
    probability: float = Field(..., ge=0, le=1)
    version: str
