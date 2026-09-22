import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from db import get_all_products, init_db
from graph import recommendation_graph

load_dotenv()

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(
    title="E-commerce AI Product Recommendation API",
    description="Intelligent product recommendation pipeline powered by LangGraph, LangChain, and LLM.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for convenience
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Request & Response Models
# ---------------------------------------------------------
class RecommendRequest(BaseModel):
    query: str = Field(
        ...,
        description="Natural language product requirement",
        json_schema_extra={"example": "Laptop under ₹60,000 with 16GB RAM"},
    )


class ExtractedRequirements(BaseModel):
    category: Optional[str] = None
    max_price: Optional[float] = None
    min_ram_gb: Optional[int] = None
    brand: Optional[str] = None
    keywords: Optional[List[str]] = []


class ProductItem(BaseModel):
    id: str
    name: str
    category: str
    brand: str
    price_inr: float
    ram_gb: Optional[int] = None
    storage: Optional[str] = None
    processor: Optional[str] = None
    rating: Optional[float] = None
    features: Optional[List[str]] = []
    description: Optional[str] = None
    match_score: Optional[int] = None
    why_recommended: Optional[str] = None


class RecommendResponse(BaseModel):
    success: bool
    query: str
    extracted_requirements: Dict[str, Any]
    total_matches: int
    summary: str
    recommendations: List[ProductItem]


# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------
@app.get("/", tags=["Health"])
def root():
    return {
        "service": "E-commerce AI Product Recommendation API",
        "status": "running",
        "endpoints": {
            "recommend": "POST /recommend",
            "products": "GET /products",
            "docs": "/docs",
        },
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}


@app.get("/products", response_model=List[ProductItem], tags=["Products"])
def list_products():
    """Returns the full catalog of available products in the database."""
    return get_all_products()


@app.post(
    "/recommend",
    response_model=RecommendResponse,
    status_code=status.HTTP_200_OK,
    tags=["Recommendation"],
)
def recommend_products(request: RecommendRequest):
    """
    Executes the LangGraph pipeline:
    Query -> Extract Requirements -> Search Product Data -> Filter Products -> LLM Recommendation -> Response
    """
    user_query = request.query.strip()
    if not user_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        initial_state = {
            "query": user_query,
            "extracted_requirements": {},
            "candidate_products": [],
            "recommendations": [],
            "summary": "",
        }

        # Run state graph
        result_state = recommendation_graph.invoke(initial_state)

        recs = result_state.get("recommendations", [])
        return RecommendResponse(
            success=True,
            query=user_query,
            extracted_requirements=result_state.get("extracted_requirements", {}),
            total_matches=len(recs),
            summary=result_state.get("summary", ""),
            recommendations=recs,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while processing recommendations: {str(e)}",
        )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run("main:app", host=host, port=port, reload=True)
