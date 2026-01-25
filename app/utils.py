import json
import re
import os
from typing import Any, Dict

def extract_json(text: str) -> Dict[str, Any]:
    """
    JSON extraction in case the model wraps JSON with extra text.
    We try:
      1) direct json.loads
      2) find first {...} block
    """
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Could not find JSON in evaluator output:\n{text}")

    candidate = match.group(0)
    return json.loads(candidate)


def read_text_file(path: str) -> str:
    """
    Reads .txt / .md files as UTF-8.
    Supports .docx if python-docx is installed.
    """
    path = path.strip().strip('"').strip("'")
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    ext = os.path.splitext(path)[1].lower()

    if ext in [".txt", ".md"]:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    if ext == ".docx":
        try:
            from docx import Document  # type: ignore
        except Exception as e:
            raise ImportError(
                "python-docx is required to read .docx files. Install: pip install python-docx"
            ) from e

        doc = Document(path)
        paras = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paras)

    raise ValueError(f"Unsupported file type: {ext}. Use .txt, .md, or .docx")


def prompt_multiline_text(label: str) -> str:
    """
    Allows user to paste multi-line text in terminal.
    End input with a single line containing: END
    """
    print(f"\nPaste {label} text now. When done, type END on a new line and press Enter.\n")
    lines = []
    while True:
        line = input()
        if line.strip() == "END":
            break
        lines.append(line)

    text = "\n".join(lines).strip()
    if not text:
        raise ValueError(f"{label} text is empty.")
    return text


def prompt_text_or_file(label: str) -> str:
    """
    Ask user whether to paste text or provide a file path.
    """
    while True:
        choice = input(f"\nProvide {label} as (1) paste text or (2) file path? Enter 1 or 2: ").strip()
        if choice == "1":
            return prompt_multiline_text(label)
        if choice == "2":
            path = input(f"Enter {label} file path (.txt/.md/.docx): ").strip()
            return read_text_file(path)
        print("Invalid choice. Please enter 1 or 2.")


def prompt_difficulty(default: str = "medium") -> str:
    valid = {"easy", "medium", "hard"}
    while True:
        d = input(f"\nSelect difficulty (easy/medium/hard) [default: {default}]: ").strip().lower()
        if not d:
            return default
        if d in valid:
            return d
        print("Invalid difficulty. Choose: easy, medium, hard.")
