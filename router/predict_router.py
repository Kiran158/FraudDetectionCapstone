from fastapi import APIRouter, HTTPException

from schemas.schemas import InvoiceRequest, FraudPredictionResponse
from services.train_invoice_fraud_model import predict_fraud

router = APIRouter(
    prefix="/fraud_detect",
    tags=["Prediction"]
)

@router.post("/predict", response_model=FraudPredictionResponse)
def predict_invoice_fraud(invoice: InvoiceRequest):
    try:
        result = predict_fraud(invoice.model_dump())
        return result

    except KeyError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Missing field: {e}"
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
