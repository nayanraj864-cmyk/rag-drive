"""Asks the running server all sample questions and saves the real answers.

    python -m scripts.ask_questions                       # writes sample_outputs.md
    python -m scripts.ask_questions --append --title "After the changes"
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import httpx

from app.config import Settings

QUESTIONS = [
    "What is our refund policy?",
    "What are our company policies on compliance?",
    "How many earned leaves does an intern get?",
    "What is the hotel limit for grade G7 in a Tier 2 city?",
    "What should I do if I lose my laptop?",
    "What does SOP-SEC-014 cover?",
    "What is the annual learning budget?",
    "What are the payment terms with Kaveri Logistics?",
    "When are supplier deliveries?",
    "What is the CEO's salary?",
    "What is our stock option policy?",
]


def ask(client: httpx.Client, question: str, key: str) -> httpx.Response:
    """Tries again when the language model is busy, which is common on a free tier."""
    for wait in (10, 20, 30, 0):
        response = client.post("/ask", json={"query": question}, headers={"X-API-Key": key})
        if response.status_code != 503 or not wait:
            break
        print(f"The language model is busy. Trying again in {wait} seconds.")
        time.sleep(wait)
    return response


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the running server all sample questions.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, default=Path("sample_outputs.md"))
    parser.add_argument("--title", default="Answers")
    parser.add_argument("--append", action="store_true", help="add to the file instead of replacing it")
    options = parser.parse_args()

    # Role -> key, from the API_KEYS line in .env
    entries = [entry.strip().rpartition(":") for entry in Settings().api_keys.get_secret_value().split(",")]
    keys = {role: key for key, _, role in entries}
    if not {"employee", "hr_leadership"} <= keys.keys():
        raise SystemExit("API_KEYS in .env needs an employee key and an hr_leadership key.")

    asks = [("employee", question) for question in QUESTIONS] + [("hr_leadership", "What is the CEO's salary?")]
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    sections = [f"# {options.title}\n\nReal output of `scripts/ask_questions.py`, {now}.\n"]
    with httpx.Client(base_url=options.url, timeout=300) as client:
        for role, question in asks:
            try:
                response = ask(client, question, keys[role])
            except httpx.ConnectError:
                raise SystemExit(f"No server at {options.url}. Start it first (see README).") from None
            if response.status_code != 200:  # don't save a file full of errors
                raise SystemExit(f"HTTP {response.status_code}: {response.text}")
            body = json.dumps(response.json(), indent=2, ensure_ascii=False)
            sections.append(f"## {question}\n\nKey: `{role}`\n\n```json\n{body}\n```\n")
            print(f"[{role}] {question}\n  {response.json()['answer']}\n  sources: {response.json()['sources']}\n")

    text = "\n".join(sections)
    if options.append and options.out.exists():
        text = options.out.read_text(encoding="utf-8") + "\n" + text
    options.out.write_text(text, encoding="utf-8")
    print(f"Saved to {options.out}")


if __name__ == "__main__":
    main()
