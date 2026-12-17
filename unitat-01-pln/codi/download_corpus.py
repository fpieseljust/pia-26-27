"""Descarrega i neteja el corpus de la unitat.

Baixa set obres de Vicente Blasco Ibáñez (1867-1928) del Projecte Gutenberg,
lleva tot el que no és narració (portades, índexs, notes, llicència) i
guarda el resultat en dades/corpus.txt.

Ús:
    python download_corpus.py
"""

import re
import time
import unicodedata
import urllib.request
from pathlib import Path

# Carpetes, relatives a aquest fitxer perquè funcione des de qualsevol lloc
DATA_DIR = Path(__file__).resolve().parent.parent / "dades"
RAW_DIR = DATA_DIR / "gutenberg"  # còpies originals (no es pugen a Git)
CORPUS_PATH = DATA_DIR / "corpus.txt"

URL_TEMPLATE = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"

# Per a cada llibre: número de Gutenberg, títol, primera frase de la narració
# i marca final. Així ens quedem només amb el text de l'autor.
BOOKS = [
    {"id": 14944, "title": "La barraca",
     "start": "Desperezóse la inmensa vega", "end": "FIN"},
    {"id": 57781, "title": "Cañas y barro",
     "start": "Como todas las tardes, la barca-correo", "end": "FIN"},
    {"id": 16413, "title": "Arroz y tartana",
     "start": "A las tres de la tarde entró doña Manuela", "end": "FIN"},
    {"id": 41746, "title": "Flor de mayo",
     "start": "Al amanecer cesó la lluvia", "end": "FIN"},
    {"id": 30122, "title": "Entre naranjos",
     "start": "—Los amigos te esperan en el casino", "end": "FIN"},
    {"id": 66514, "title": "Cuentos valencianos",
     "start": "Desde Cullera a Sagunto", "end": "FIN"},
    {"id": 27736, "title": "La condenada",
     "start": "Catorce meses llevaba Rafael", "end": "FIN"},
]


def download(book_id: int) -> str:
    """Baixa un llibre (o el llig de la còpia local si ja el tenim)."""
    path = RAW_DIR / f"pg{book_id}.txt"
    if not path.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        url = URL_TEMPLATE.format(id=book_id)
        request = urllib.request.Request(url, headers={"User-Agent": "corpus-downloader"})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
        time.sleep(1)  # una pausa xicoteta per no saturar el servidor
    return path.read_text(encoding="utf-8-sig")


def extract_narrative(text: str, start: str, end: str) -> str:
    """Retalla el text des de la frase inicial fins a la línia final (exclosa)."""
    text = text.replace("\r\n", "\n")
    begin = text.index(start)
    finish = re.search(rf"^\s*{end}\.?\s*$", text[begin:], flags=re.MULTILINE)
    return text[begin:begin + finish.start()]


def clean(text: str) -> str:
    """Normalitza el text: un paràgraf per línia i sense marques tipogràfiques."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("’", "'")
    # Il·lustracions: [Ilustración], [Illustration: ...]
    text = re.sub(r"\[Il+ustra[^\]]*\]", "", text)
    # Cursives _així_ i negretes =així=: ens quedem només amb les paraules
    text = text.replace("_", "")
    text = re.sub(r"=([^=\n]+)=", r"\1", text)
    # Crides a notes [1], marques de vers /* ... */ i separadors * * * * *
    text = re.sub(r"\[\d+\]", "", text)
    text = text.replace("/*", "").replace("*/", "")
    text = re.sub(r"^\s*(\*\s*)+$", "", text, flags=re.MULTILINE)
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        # Gutenberg talla les línies a ~70 caràcters: les tornem a ajuntar
        paragraph = " ".join(line.strip() for line in block.splitlines())
        paragraph = re.sub(r" {2,}", " ", paragraph).strip()
        if paragraph:
            paragraphs.append(paragraph)
    return "\n".join(paragraphs)


def main() -> None:
    parts = []
    for book in BOOKS:
        raw = download(book["id"])
        narrative = clean(extract_narrative(raw, book["start"], book["end"]))
        parts.append(narrative)
        print(f"{book['title']:<22} {len(narrative):>9,} caràcters")
    corpus = "\n\n".join(parts) + "\n"
    CORPUS_PATH.write_text(corpus, encoding="utf-8")
    print(f"{'Total':<22} {len(corpus):>9,} caràcters")
    print(f"Vocabulari: {len(set(corpus))} caràcters diferents")
    print(f"Guardat en {CORPUS_PATH}")


if __name__ == "__main__":
    main()
