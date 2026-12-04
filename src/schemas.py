from typing import Literal, Optional
from pydantic import BaseModel, Field


class ControllingMetadata(BaseModel):
    """Schema semântico que elimina ambiguidades em documentos financeiros."""

    doc_id: str
    fiscal_year: int = Field(..., description="Ano fiscal do relatório (ex: 2025, 2026)")
    quarter: Literal["Q1", "Q2", "Q3", "Q4"]
    business_unit: Literal["Mobility_Solutions", "Industrial_Tech", "Consumer_Goods"]
    report_type: Literal["Actual", "Budget", "Forecast"]
    metric_category: Literal["EBITDA", "Operating_Margin", "OPEX", "CAPEX"]


class QuerySemanticFilter(BaseModel):
    """Filtro extraído da pergunta do analista antes da busca vetorial."""

    fiscal_year: Optional[int] = None
    quarter: Optional[Literal["Q1", "Q2", "Q3", "Q4"]] = None
    business_unit: Optional[Literal["Mobility_Solutions", "Industrial_Tech", "Consumer_Goods"]] = None
    report_type: Optional[Literal["Actual", "Budget", "Forecast"]] = None
