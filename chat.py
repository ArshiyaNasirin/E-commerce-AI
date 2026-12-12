import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["GRPC_VERBOSITY"] = "ERROR"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from tracing import (
    configure_langsmith,
    flush_langsmith_traces,
    get_langsmith_run_config,
)

langsmith_status = configure_langsmith()

from graph import recommendation_graph


def print_banner():
    print("\n" + "=" * 36)
    print("AI E-Commerce Product Recommendation")
    print("=" * 36)
    print("(Type 'exit' or 'quit' to close)\n")


def check_api_key():
    """Checks for GEMINI_API_KEY and LangSmith configuration and provides clear feedback."""
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not gemini_key or gemini_key.strip() in ["", "your_gemini_api_key_here"]:
        print("[Notice] GEMINI_API_KEY is not set in .env.")
        print("         The system will use the intelligent fallback engine.")
        print("         To enable Gemini AI, add GEMINI_API_KEY=your_key in your .env file.")
    else:
        print("[Info] Gemini API key detected and configured.")

    if langsmith_status.get("enabled"):
        print(f"[Info] LangSmith tracing enabled (project: {langsmith_status.get('project')}).\n")
    else:
        print("[Notice] LangSmith tracing is disabled (set LANGSMITH_API_KEY in .env to enable).\n")


def format_inr(amount):
    """Format numeric price into INR currency style."""
    if amount is None:
        return "Not specified"
    try:
        return f"₹{int(amount):,}"
    except (ValueError, TypeError):
        return f"₹{amount}"


def display_results(result_state: dict):
    reqs = result_state.get("extracted_requirements", {})
    recs = result_state.get("recommendations", [])
    summary = result_state.get("summary", "")

    print("\nExtracted Requirements:")
    print(f"Category: {reqs.get('category') or 'Any'}")
    print(f"Maximum Price: {format_inr(reqs.get('max_price'))}")
    print(f"Minimum RAM: {str(reqs.get('min_ram_gb')) + 'GB' if reqs.get('min_ram_gb') else 'Any'}")

    print("\nRecommended Products:")
    if not recs:
        print("No products matched your exact criteria.")
    else:
        for idx, item in enumerate(recs, start=1):
            price_display = format_inr(item.get("price_inr"))
            ram_info = f"{item.get('ram_gb')}GB RAM" if item.get("ram_gb") else "N/A RAM"
            rating_info = f"Rating: {item.get('rating', 'N/A')}"
            print(f"{idx}. {item.get('name')} - {price_display}")
            print(f"   {ram_info} | {rating_info}\n")

    print("AI Summary:")
    print(summary if summary else "No summary available.")
    print("-" * 36)


def main():
    print_banner()
    check_api_key()

    try:
        while True:
            try:
                print("Enter your requirement:")
                user_input = input("> ").strip()

                if user_input.lower() in ["exit", "quit", "q"]:
                    print("\nThank you for using AI E-Commerce Product Recommendation. Goodbye!")
                    break

                if not user_input:
                    print("[Error] Input cannot be empty. Please enter a requirement like 'Laptop under 60000 with 16GB RAM'.\n")
                    continue

                print("\nProcessing...")

                initial_state = {
                    "query": user_input,
                    "extracted_requirements": {},
                    "candidate_products": [],
                    "recommendations": [],
                    "summary": "",
                }

                run_config = get_langsmith_run_config(
                    source="cli",
                    metadata={"entrypoint": "chat.py"},
                )
                result_state = recommendation_graph.invoke(initial_state, config=run_config)
                flush_langsmith_traces()
                display_results(result_state)

            except KeyboardInterrupt:
                print("\n\nSession terminated by user. Goodbye!")
                break
            except Exception as e:
                print(f"\n[Error] Failed to process recommendation: {str(e)}")
                print("Please try again with another query or check your connection/API configuration.\n")
    finally:
        flush_langsmith_traces()


if __name__ == "__main__":
    main()
