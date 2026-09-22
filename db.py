import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
JSON_FILE = DATA_DIR / "products.json"
DB_FILE = DATA_DIR / "ecommerce.db"


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize SQLite database with product records from JSON."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS products (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                brand TEXT NOT NULL,
                price_inr REAL NOT NULL,
                ram_gb INTEGER,
                storage TEXT,
                processor TEXT,
                rating REAL,
                features TEXT,
                description TEXT
            )
            """
        )

        cursor.execute("SELECT COUNT(*) FROM products")
        count = cursor.fetchone()[0]

        if count == 0 and JSON_FILE.exists():
            with open(JSON_FILE, "r", encoding="utf-8") as f:
                products = json.load(f)

            for p in products:
                cursor.execute(
                    """
                    INSERT OR REPLACE INTO products (
                        id, name, category, brand, price_inr, ram_gb, storage, processor, rating, features, description
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        p.get("id"),
                        p.get("name"),
                        p.get("category"),
                        p.get("brand"),
                        p.get("price_inr"),
                        p.get("ram_gb"),
                        p.get("storage"),
                        p.get("processor"),
                        p.get("rating"),
                        json.dumps(p.get("features", [])),
                        p.get("description"),
                    ),
                )
            conn.commit()


def row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    item = dict(row)
    if "features" in item and item["features"]:
        try:
            item["features"] = json.loads(item["features"])
        except Exception:
            item["features"] = []
    return item


def get_all_products() -> List[Dict[str, Any]]:
    init_db()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM products")
        rows = cursor.fetchall()
        return [row_to_dict(r) for r in rows]


def search_and_filter_products(
    category: Optional[str] = None,
    max_price: Optional[float] = None,
    min_ram_gb: Optional[int] = None,
    brand: Optional[str] = None,
    keywords: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Filter products according to extracted criteria with sensible fallback logic."""
    init_db()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        query = "SELECT * FROM products WHERE 1=1"
        params: List[Any] = []

        if category:
            query += " AND LOWER(category) = LOWER(?)"
            params.append(category.strip())

        if max_price is not None and max_price > 0:
            query += " AND price_inr <= ?"
            params.append(max_price)

        if min_ram_gb is not None and min_ram_gb > 0:
            query += " AND ram_gb >= ?"
            params.append(min_ram_gb)

        if brand:
            query += " AND LOWER(brand) LIKE LOWER(?)"
            params.append(f"%{brand.strip()}%")

        query += " ORDER BY rating DESC, price_inr ASC"
        cursor.execute(query, params)
        rows = cursor.fetchall()
        results = [row_to_dict(r) for r in rows]

        # If strict filtering returns empty (e.g. price slightly lower or category slight mismatch),
        # perform a relaxed keyword/category search
        if not results and (category or keywords):
            fallback_query = "SELECT * FROM products WHERE 1=1"
            fallback_params: List[Any] = []
            if category:
                fallback_query += " AND LOWER(category) = LOWER(?)"
                fallback_params.append(category.strip())
            fallback_query += " ORDER BY rating DESC LIMIT 3"
            cursor.execute(fallback_query, fallback_params)
            results = [row_to_dict(r) for r in cursor.fetchall()]

        return results
