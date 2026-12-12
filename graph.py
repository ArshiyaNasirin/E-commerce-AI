import json
import os
import re
from typing import Any, Dict, List, Optional, TypedDict

from tracing import configure_langsmith

configure_langsmith()

from langgraph.graph import END, START, StateGraph
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import get_current_run_tree, traceable

from db import search_and_filter_products


class AgentState(TypedDict):
    query: str
    extracted_requirements: Dict[str, Any]
    candidate_products: List[Dict[str, Any]]
    recommendations: List[Dict[str, Any]]
    summary: str


def get_llm():
    """Initializes the configured LLM provider or returns None for fallback."""
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")

    provider = os.getenv("LLM_PROVIDER", "").lower()
    if not provider:
        if gemini_key:
            provider = "gemini"
        elif openai_key:
            provider = "openai"
        elif groq_key:
            provider = "groq"
        else:
            provider = "gemini"

    try:
        if (provider == "gemini" or gemini_key) and gemini_key:
            from langchain_google_genai import ChatGoogleGenerativeAI
            model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
            return ChatGoogleGenerativeAI(model=model, google_api_key=gemini_key)
        elif provider == "openai" and openai_key:
            from langchain_openai import ChatOpenAI
            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            return ChatOpenAI(model=model, temperature=0.2)
        elif provider == "groq" and groq_key:
            from langchain_groq import ChatGroq
            model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
            return ChatGroq(model=model, temperature=0.2)
    except Exception as e:
        print(f"[Warning] Failed to initialize LLM provider '{provider}': {e}. Using rule-based fallback.")
    return None


def fallback_extract(query: str) -> Dict[str, Any]:
    """Rule-based extraction when no LLM API key is present."""
    q_lower = query.lower()

    category = None
    if any(w in q_lower for w in ["laptop", "notebook", "pc", "macbook", "computer"]):
        category = "laptop"
    elif any(w in q_lower for w in ["phone", "mobile", "smartphone", "android", "iphone"]):
        category = "smartphone"
    elif any(w in q_lower for w in ["headphone", "earphone", "audio", "earbuds"]):
        category = "audio"

    max_price = None
    k_match = re.search(r'(?:under|below|less than|<|budget\s*(?:of)?)\s*(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*k\b', q_lower)
    if k_match:
        max_price = float(k_match.group(1)) * 1000
    else:
        num_match = re.search(r'(?:under|below|less than|<|budget\s*(?:of)?)\s*(?:₹|rs\.?|inr)?\s*([\d,]+)', q_lower)
        if num_match:
            clean_num = num_match.group(1).replace(",", "")
            try:
                max_price = float(clean_num)
            except ValueError:
                pass

    min_ram_gb = None
    ram_match = re.search(r'(\d+)\s*(?:gb|gigabyte)\s*(?:ram)?', q_lower)
    if ram_match:
        min_ram_gb = int(ram_match.group(1))

    brand = None
    for b in ["lenovo", "hp", "acer", "asus", "dell", "apple", "samsung", "oneplus", "sony"]:
        if b in q_lower:
            brand = b
            break

    return {
        "category": category,
        "max_price": max_price,
        "min_ram_gb": min_ram_gb,
        "brand": brand,
        "keywords": [w for w in ["gaming", "student", "work", "thin", "fast", "battery"] if w in q_lower],
    }


def _extract_text_content(content: Any) -> str:
    """Extract raw string from LLM content (string or list of dicts/parts)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and "text" in part:
                parts.append(part["text"])
            elif hasattr(part, "text"):
                parts.append(str(part.text))
            else:
                parts.append(str(part))
        return "".join(parts).strip()
    return str(content).strip()


def _annotate_current_run(
    metadata: Optional[Dict[str, Any]] = None,
    tags: Optional[List[str]] = None,
) -> None:
    """Attach metadata/tags to the active LangSmith run if tracing is enabled."""
    try:
        run_tree = get_current_run_tree()
        if run_tree is None:
            return
        if metadata:
            run_tree.add_metadata(metadata)
        if tags:
            run_tree.add_tags(tags)
    except Exception:
        pass


@traceable(name="llm_extract_requirements", run_type="chain")
def _invoke_extraction_llm(llm: Any, query: str) -> Dict[str, Any]:
    """Invoke LLM to extract structured filters and parse JSON output."""
    system_prompt = (
        "You are an AI e-commerce assistant. Extract search filters from user queries into JSON format.\n"
        "Fields to extract:\n"
        "- category: string or null (e.g., 'laptop', 'smartphone', 'audio')\n"
        "- max_price: number in INR or null (e.g., 60000 for ₹60,000 or 60k)\n"
        "- min_ram_gb: integer in GB or null (e.g., 16 for 16GB RAM)\n"
        "- brand: string or null (e.g., 'Lenovo', 'HP', 'ASUS')\n"
        "- keywords: array of strings describing key user needs\n\n"
        "Respond ONLY with a valid JSON object."
    )

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"User Query: {query}"),
    ])
    content = _extract_text_content(response.content)
    if content.startswith("```json"):
        content = content[7:]
    if content.startswith("```"):
        content = content[3:]
    if content.endswith("```"):
        content = content[:-3]
    return json.loads(content.strip())


def extract_requirements_node(state: AgentState) -> Dict[str, Any]:
    """Node 1: Extract structured requirements from user natural language query."""
    query = state["query"]
    llm = get_llm()

    if llm is None:
        _annotate_current_run(
            metadata={"used_fallback": True, "fallback_reason": "no_llm_configured"},
            tags=["fallback"],
        )
        extracted = fallback_extract(query)
        return {"extracted_requirements": extracted}

    try:
        extracted = _invoke_extraction_llm(llm, query)
        _annotate_current_run(metadata={"used_fallback": False})
    except Exception as e:
        print(f"[Warning] LLM extraction failed: {e}. Falling back to rule-based extraction.")
        _annotate_current_run(
            metadata={
                "used_fallback": True,
                "fallback_reason": "llm_error",
                "llm_error": str(e),
            },
            tags=["fallback", "llm-error"],
        )
        extracted = fallback_extract(query)

    return {"extracted_requirements": extracted}


@traceable(name="sqlite_search_and_filter", run_type="retriever")
def _traced_search_and_filter(
    category: Optional[str] = None,
    max_price: Optional[float] = None,
    min_ram_gb: Optional[int] = None,
    brand: Optional[str] = None,
    keywords: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Traced wrapper around SQLite catalog search and filtering."""
    return search_and_filter_products(
        category=category,
        max_price=max_price,
        min_ram_gb=min_ram_gb,
        brand=brand,
        keywords=keywords,
    )


def filter_products_node(state: AgentState) -> Dict[str, Any]:
    """Node 2: Search and filter the product catalog using extracted requirements."""
    reqs = state.get("extracted_requirements", {})
    candidates = _traced_search_and_filter(
        category=reqs.get("category"),
        max_price=reqs.get("max_price"),
        min_ram_gb=reqs.get("min_ram_gb"),
        brand=reqs.get("brand"),
        keywords=reqs.get("keywords"),
    )
    _annotate_current_run(metadata={"candidate_count": len(candidates)})
    return {"candidate_products": candidates}


@traceable(name="llm_generate_recommendations", run_type="chain")
def _invoke_recommendation_llm(
    llm: Any,
    query: str,
    reqs: Dict[str, Any],
    candidates: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Invoke LLM to rank candidates and synthesize recommendation explanations."""
    system_prompt = (
        "You are an expert tech product consultant for an e-commerce platform.\n"
        "Given the user's query and a list of matching candidate products, evaluate each candidate.\n"
        "Respond ONLY with a valid JSON object formatted as:\n"
        "{\n"
        '  "summary": "Brief executive summary of top picks and trade-offs",\n'
        '  "recommendations": [\n'
        "    {\n"
        '      "product_id": "id",\n'
        '      "match_score": 95,\n'
        '      "why_recommended": "Clear reason why this fits the user\'s specific query and budget"\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    user_content = (
        f"User Query: {query}\n"
        f"Extracted Requirements: {json.dumps(reqs)}\n"
        f"Candidate Products:\n{json.dumps(candidates, indent=2)}"
    )

    res = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ])
    text = _extract_text_content(res.content)
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    parsed = json.loads(text.strip())

    prod_map = {p["id"]: p for p in candidates}
    enriched = []
    for rec in parsed.get("recommendations", []):
        pid = rec.get("product_id")
        if pid in prod_map:
            item = dict(prod_map[pid])
            item["match_score"] = rec.get("match_score", 90)
            item["why_recommended"] = rec.get("why_recommended", "")
            enriched.append(item)

    if enriched:
        return {
            "recommendations": enriched,
            "summary": parsed.get("summary", "Top recommendations based on your preferences."),
        }
    return None


def recommend_node(state: AgentState) -> Dict[str, Any]:
    """Node 3: Use LLM reasoning to explain matches and provide final recommendations."""
    query = state["query"]
    reqs = state.get("extracted_requirements", {})
    candidates = state.get("candidate_products", [])
    llm = get_llm()

    if not candidates:
        _annotate_current_run(metadata={"candidate_count": 0, "used_fallback": False})
        return {
            "recommendations": [],
            "summary": "No products found matching all specified criteria. Try relaxing your budget or RAM requirements.",
        }

    if llm:
        try:
            llm_result = _invoke_recommendation_llm(llm, query, reqs, candidates)
            if llm_result is not None:
                _annotate_current_run(metadata={"used_fallback": False})
                return llm_result
            _annotate_current_run(
                metadata={
                    "used_fallback": True,
                    "fallback_reason": "empty_llm_recommendations",
                },
                tags=["fallback"],
            )
        except Exception as e:
            print(f"[Warning] LLM recommendation failed: {e}. Using deterministic reasoning.")
            _annotate_current_run(
                metadata={
                    "used_fallback": True,
                    "fallback_reason": "llm_error",
                    "llm_error": str(e),
                },
                tags=["fallback", "llm-error"],
            )
    else:
        _annotate_current_run(
            metadata={"used_fallback": True, "fallback_reason": "no_llm_configured"},
            tags=["fallback"],
        )

    recommendations = []
    max_budget = reqs.get("max_price") or 60000
    for p in candidates:
        diff = max_budget - p["price_inr"]
        savings_text = f"saving ₹{int(diff):,}" if diff > 0 else "right at budget"
        reasons = [
            f"Equipped with {p.get('ram_gb', 'N/A')}GB RAM meeting your multi-tasking need.",
            f"Priced at ₹{p['price_inr']:,} ({savings_text} under ₹{int(max_budget):,}).",
            f"Rated {p.get('rating', 'N/A')}/5 stars by verified buyers.",
        ]
        item = dict(p)
        item["match_score"] = 92 if p["price_inr"] <= max_budget else 80
        item["why_recommended"] = " ".join(reasons)
        recommendations.append(item)

    summary = (
        f"Found {len(candidates)} product(s) matching your request. "
        f"Top choice is {candidates[0]['name']} at ₹{candidates[0]['price_inr']:,}."
    )
    return {"recommendations": recommendations, "summary": summary}


def create_recommendation_graph():
    builder = StateGraph(AgentState)

    builder.add_node("extract_requirements", extract_requirements_node)
    builder.add_node("filter_products", filter_products_node)
    builder.add_node("recommend", recommend_node)

    builder.add_edge(START, "extract_requirements")
    builder.add_edge("extract_requirements", "filter_products")
    builder.add_edge("filter_products", "recommend")
    builder.add_edge("recommend", END)

    return builder.compile()


recommendation_graph = create_recommendation_graph()
