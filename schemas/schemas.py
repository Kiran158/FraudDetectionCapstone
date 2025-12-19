from pydantic import BaseModel

class InvoiceRequest(BaseModel):
    vendor_name: str 
    invoice_amount: float 
    tax_amount: float 
    line_items_count: int 
    payment_terms: int 
    currency: str 
    invoice_age_days: int


class FraudPredictionResponse(BaseModel):
    fraud_probability: float 
    prediction: str 

class TrainingResponse(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: list
    train_samples: int
    test_samples: int
    model_path: str