# E-commerce AI Product Recommendation API

Backend implementation of an **E-commerce AI Product Recommendation API** built with **FastAPI, LangChain, LangGraph, and an LLM**.

It translates unstructured, natural language user queries (e.g., *"Laptop under ₹60,000 with 16GB RAM"*) into structured queries, filters a product catalog, and generates personalized recommendations with reasoning.

---

## 🚀 Recommendation Flow (LangGraph)

```
User Query
    │
    ▼
[ LangGraph StateGraph ]
    │
    ├── 1. Extract Requirements Node (Extracts category, budget, min RAM, brand, etc.)
    │
    ├── 2. Search & Filter Node (Queries SQLite catalog with extracted constraints)
    │
    └── 3. LLM Recommendation Node (Synthesizes reasoning, match scores & recommendations)
    │
    ▼
JSON Response
```

---

## 📁 Project Structure

```
.
├── .env.example          # Environment variables template
├── .env                  # Your active environment configuration
├── requirements.txt      # Python dependencies
├── chat.py               # Interactive terminal / CLI recommendation interface
├── db.py                 # SQLite database initialization & querying
├── graph.py              # LangGraph workflow, state, and nodes
├── tracing.py            # LangSmith configuration, run tags, and trace flushing
├── main.py               # FastAPI application with /recommend endpoint
├── data/
│   ├── products.json     # Sample product catalog
│   └── ecommerce.db      # SQLite database (auto-generated)
└── README.md             # Documentation and usage guide
```

---

## 🛠️ Setup & Installation

### 1. Clone or Open the Project
Ensure you are in the project root directory:
```bash
cd "E-commerce AI"
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
copy .env.example .env     # Windows
cp .env.example .env       # macOS / Linux
```

Edit `.env` to configure your preferred LLM provider:
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-1.5-flash
```
*(Supports `openai`, `gemini`, and `groq`. If no API key is provided, an intelligent rule-based fallback automatically activates so the service functions immediately).*

### 5. Configure LangSmith Tracing
Add your LangSmith credentials to `.env`:
```env
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=ecommerce-ai-recommender
```
When `LANGSMITH_API_KEY` is configured, both the FastAPI server and the CLI automatically send traces to LangSmith, capturing:
- **LangGraph workflow** execution (`extract_requirements`, `filter_products`, `recommend`)
- **LLM calls** (`ChatGoogleGenerativeAI`, `ChatOpenAI`, `ChatGroq`) with prompts, responses, and token usage
- **SQLite catalog filtering** (`sqlite_search_and_filter`) inputs and matched candidates
- **Execution time** (latency per workflow, node, and LLM call)
- **Errors & fallbacks** (LLM/JSON errors and fallback metadata/tags)
- **Source tags**: `fastapi` for `/recommend` API requests and `cli` for `chat.py` sessions

---

## 🏃 Running the Application

Start the FastAPI server:
```bash
python main.py
```
Or directly with Uvicorn:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Or run the interactive CLI:
```bash
python chat.py
```

The interactive API documentation (Swagger UI) is available at:
👉 **`http://localhost:8000/docs`**

---

## 📡 API Endpoints

### 1. Recommend Products
- **Endpoint**: `POST /recommend`
- **Description**: Accepts a natural language query and executes the LangGraph pipeline.

#### Request Body
```json
{
  "query": "Laptop under ₹60,000 with 16GB RAM"
}
```

#### Example cURL
```bash
curl -X POST "http://localhost:8000/recommend" \
     -H "Content-Type: application/json" \
     -d '{"query": "Laptop under ₹60,000 with 16GB RAM"}'
```

#### Sample Response
```json
{
  "success": true,
  "query": "Laptop under ₹60,000 with 16GB RAM",
  "extracted_requirements": {
    "category": "laptop",
    "max_price": 60000,
    "min_ram_gb": 16,
    "brand": null,
    "keywords": []
  },
  "total_matches": 3,
  "summary": "Found 3 product(s) matching your request. Top choice is Lenovo IdeaPad Slim 3 at ₹54,990.",
  "recommendations": [
    {
      "id": "prod_001",
      "name": "Lenovo IdeaPad Slim 3",
      "category": "laptop",
      "brand": "Lenovo",
      "price_inr": 54990,
      "ram_gb": 16,
      "storage": "512GB SSD",
      "processor": "AMD Ryzen 5 7520U",
      "rating": 4.3,
      "features": [
        "15.6 inch FHD IPS Display",
        "16GB LPDDR5 RAM",
        "Fast Charging",
        "Backlit Keyboard"
      ],
      "description": "Slim and lightweight everyday laptop with high-speed 16GB RAM, ideal for multitasking, office work, and programming.",
      "match_score": 92,
      "why_recommended": "Equipped with 16GB RAM meeting your multi-tasking need. Priced at ₹54,990 (saving ₹5,010 under ₹60,000). Rated 4.3/5 stars by verified buyers."
    },
    {
      "id": "prod_004",
      "name": "ASUS Vivobook 16X",
      "category": "laptop",
      "brand": "ASUS",
      "price_inr": 59990,
      "ram_gb": 16,
      "storage": "512GB SSD",
      "processor": "AMD Ryzen 5 5600H",
      "rating": 4.5,
      "features": [
        "16 inch WUXGA 16:10",
        "16GB DDR4 RAM",
        "H-series high-performance processor",
        "Privacy shutter webcam"
      ],
      "description": "High-performance laptop with 16:10 expansive display, powerful 45W Ryzen 5 H-series processor, and 16GB RAM right at the ₹60,000 budget.",
      "match_score": 92,
      "why_recommended": "Equipped with 16GB RAM meeting your multi-tasking need. Priced at ₹59,990 (saving ₹10 under ₹60,000). Rated 4.5/5 stars by verified buyers."
    }
  ]
}
```

---

### 2. Full Catalog
- **Endpoint**: `GET /products`
- **Description**: Returns all catalog items stored in the SQLite database.

### 3. Health Check
- **Endpoint**: `GET /health`
- **Description**: Returns service health status.
