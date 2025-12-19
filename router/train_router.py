from fastapi import APIRouter, HTTPException
import pandas as pd

from schemas.schemas import TrainingResponse
from services.train_invoice_fraud_model import train_model

router = APIRouter(
    prefix="/fraud_detect",
    tags=["Training"]
)

@router.post("/train", response_model=TrainingResponse)
def train_invoice_fraud():
    try:
        df = pd.read_excel("data/d365_invoices_fraud.xlsx")
        metrics = train_model(df)
        return metrics

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Training Excel file not found"
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
