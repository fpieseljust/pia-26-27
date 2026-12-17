# Dades de la unitat 1

## Corpus: novel·les valencianes de Vicente Blasco Ibáñez

El fitxer [`corpus.txt`](corpus.txt) conté set obres en castellà de Vicente Blasco Ibáñez (València, 1867 – Menton, 1928), totes ambientades a València. Ocupa uns 2,5 MB (2.518.408 caràcters) i té 98 caràcters diferents.

| Obra | Any | Projecte Gutenberg | Caràcters |
|---|---|---|---|
| *La barraca* | 1898 | [#14944](https://www.gutenberg.org/ebooks/14944) | 310.243 |
| *Cañas y barro* | 1902 | [#57781](https://www.gutenberg.org/ebooks/57781) | 436.242 |
| *Arroz y tartana* | 1894 | [#16413](https://www.gutenberg.org/ebooks/16413) | 535.871 |
| *Flor de mayo* | 1895 | [#41746](https://www.gutenberg.org/ebooks/41746) | 317.417 |
| *Entre naranjos* | 1900 | [#30122](https://www.gutenberg.org/ebooks/30122) | 478.936 |
| *Cuentos valencianos* | 1896 | [#66514](https://www.gutenberg.org/ebooks/66514) | 236.898 |
| *La condenada* | 1900 | [#27736](https://www.gutenberg.org/ebooks/27736) | 202.788 |

Els anys de publicació són els habituals de les primeres edicions [REVISAR].

## Llicència

- **Domini públic.** L'autor va morir el 1928. A Espanya, les obres d'autors morts abans del 7 de desembre de 1987 passen a domini públic 80 anys després de la mort; per tant, aquestes obres ho són des de l'1 de gener de 2009. El Projecte Gutenberg les marca com a domini públic als EUA.
- **Marca Projecte Gutenberg.** La llicència de Gutenberg permet redistribuir el text sense restriccions si se'n lleva tota referència al projecte. L'script de neteja ho fa: només guarda la narració de l'autor.

## Com es regenera

```bash
cd unitat-01-pln/codi
python download_corpus.py
```

L'script [`download_corpus.py`](../codi/download_corpus.py):

1. Baixa cada llibre de `https://www.gutenberg.org/cache/epub/<id>/pg<id>.txt` i en guarda una còpia en `dades/gutenberg/`. Aquesta carpeta no es puja a Git.
2. Es queda només amb la narració, des de la primera frase fins a la línia `FIN`. Lleva portades, índexs, catàlegs d'obres, notes de transcripció i el text de la llicència.
3. Lleva les marques tipogràfiques (`_cursiva_`, `=negreta=`, crides a notes `[1]`, separadors `* * *`) i ajunta en una línia cada paràgraf, que Gutenberg talla cada 70 caràcters.

!!! note "Ortografia antiga"
    Algunes edicions mantenen l'ortografia de l'època: «á» com a preposició, «Desperezóse»… El model també l'aprendrà.

!!! warning "No el baixeu tota la classe alhora"
    Gutenberg pot bloquejar moltes descàrregues des de la mateixa xarxa. A classe, useu el `corpus.txt` que ja hi ha al repositori.
