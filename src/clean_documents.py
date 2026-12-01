"""Extract and clean public PDF/HTML sources for training data preparation."""
from pathlib import Path
import re
from bs4 import BeautifulSoup
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "cleaned"
OUT.mkdir(parents=True, exist_ok=True)

def clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\r", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    lines = [x.strip() for x in text.split("\n")]
    # Remove repeated page-number-only lines and common extraction noise.
    lines = [x for x in lines if x and not re.fullmatch(r"(?:Page )?\d+(?: of \d+)?", x, re.I)]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def extract(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages, 1):
            t = page.extract_text() or ""
            pages.append(f"[PAGE {i}]\n{t}")
        return "\n\n".join(pages)
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "lxml")
    for tag in soup(["script", "style", "noscript"]): tag.decompose()
    return soup.get_text("\n")

def main():
    for path in RAW.glob("*"):
        if path.suffix.lower() not in {".pdf", ".html"}: continue
        try:
            text = clean(extract(path))
            out = OUT / (path.stem + ".txt")
            out.write_text(text, encoding="utf-8")
            print(out, len(text), "chars")
        except Exception as e:
            print("FAILED", path, e)

if __name__ == "__main__": main()
