# Unitat 1. Crea el teu propi model de llenguatge

## Resultat final

Cada alumne entrena des de zero, en el seu ordinador, un xicotet model de tipus GPT (Transformer només amb descodificador) que genera text caràcter a caràcter a l'estil de les novel·les valencianes de Blasco Ibáñez.

Què **no** serà: un assistent com ChatGPT. Imitarà l'estil del corpus, però no raonarà ni contestarà preguntes. Cal dir-ho als alumnes el primer dia.

## Decisions

| Tema | Decisió |
|---|---|
| Enfocament | Els apunts expliquen el codi **complet**, peça a peça. Les pràctiques demanen executar-lo, comprovar-lo, interpretar-lo i modificar-lo. Les variacions de les pràctiques es marquen amb `# TODO:`. |
| PyTorch | Els alumnes vénen de Keras. Els apunts inclouen seccions «De Keras a PyTorch» quan apareix cada peça nova: tensors, `nn.Module`, bucle d'entrenament. |
| Matemàtiques | Només la fórmula i una explicació breu del concepte, sense derivacions. Sempre amb un exemple numèric menut. |
| Tokenització | Per caràcters (BPE, com a ampliació) |
| Corpus | 7 obres de Blasco Ibáñez en castellà, de domini públic: 2,5 MB i 98 caràcters diferents. Font i llicència en [dades/README.md](dades/README.md). |
| Configuració | Ràpida per a classe: 4 capes, 4 caps, dimensió 128, context 64, lot 32 (0,83 M de paràmetres). Vegeu l'apartat «Hiperparàmetres». |
| Entrenament | 7,7 minuts en CPU amb la configuració ràpida i `train.py` definitiu (vegeu més avall). |
| Durada | 4 sessions d'1 hora |
| Jupyter | El codi del model va en fitxers `.py`. Cada pràctica té un *notebook* que els importa per a explorar, visualitzar i fer les variacions. L'entrenament llarg es llança des del terminal (`python train.py`). |
| Lliurament | Captures de pantalla en un PDF. Vegeu l'apartat «Avaluació». |
| Referència | Andrej Karpathy, [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY) i [nanoGPT](https://github.com/karpathy/nanoGPT) (MIT). Cal citar-ho en els apunts. |

## Índex

| # | Apunts | Pràctica (amb *notebook*) | Estat |
|---|---|---|---|
| 0 | [Les peces d'un model Transformer](apunts/00-peces-d-un-transformer.md): mapa conceptual sense codi (tokenitzador, *embeddings*, atenció, bloc, capçal de sortida, codificador i descodificador, preentrenament i ajust fi) i comparació amb GPT-2 | Lectura a casa abans de la sessió 1 | Fet |
| 1 | [Del text als números](apunts/01-del-text-als-numeros.md): què és un model de llenguatge, de Keras a PyTorch (tensors), corpus, vocabulari, tokens i lots | [p1. Entorn, corpus i tokens](practiques/p1-entorn-i-tokens.md): instal·lar, explorar el corpus, codificar i descodificar, veure un lot, passar els tests en VS Code | Fet |
| 2 | [Predir el token següent](apunts/02-predir-el-token-seguent.md): *embeddings*, *logits*, *softmax*, entropia creuada, bucle d'entrenament (de `fit()` al bucle manual) i model de bigrames | [p2. El model de bigrames](practiques/p2-bigrames.md): pèrdua inicial, sobreajust d'un lot, entrenament i primer text generat | Fet |
| 3 | [Atenció i bloc Transformer](apunts/03-atencio-i-transformer.md): consultes, claus i valors, màscara causal, multicap, MLP, residuals, normalització i GPT complet | [p3. Entrenar el GPT](practiques/p3-gpt.md): llançar l'entrenament al principi i, mentrestant, explorar un cap d'atenció i la màscara en el *notebook* | Fet |
| 4 | [Entrenar bé i generar](apunts/04-entrenar-i-generar.md): validació, sobreajust, punts de control, temperatura, *top-k*; límits, biaixos, llicències i consum | [p4. Corbes i generació](practiques/p4-generar-text.md): dibuixar les corbes, generar mostres i comparar-les amb el bigrama; ampliació amb corpus propi | Fet |

Fitxers previstos: `apunts/00-peces-d-un-transformer.md`, `01-del-text-als-numeros.md`, `02-predir-el-token-seguent.md`, `03-atencio-i-transformer.md`, `04-entrenar-i-generar.md` i `practiques/p1-entorn-i-tokens.md`, `p2-bigrames.md`, `p3-gpt.md`, `p4-generar-text.md`.

**Fet fins ara:** entorn del professor, corpus i script de descàrrega, configuració de la web, tot el codi `.py` amb els tests (16 en verd), els apunts 0–4 i les pràctiques 1–4 amb els seus *notebooks*. Revisió de claredat (17/12/2026): cada concepte matemàtic (logaritme, exponencial, *softmax*, gradient, producte escalar, mitjana, variància…), cada sigla i cada lletra de forma s'explica la primera vegada, amb exemples numèrics calculats.

**Organització de cada sessió:** uns 25 minuts d'explicació i uns 35 de pràctica (nivell bàsic). Els nivells mitjà i ampliació es fan fora de classe. L'apunt 0 es llig a casa abans de la sessió 1, i en els primers minuts de la sessió 1 es comenta el mapa de la secció 0.2.

## Entorn

Python 3.12 i un entorn virtual. Les instruccions completes aniran en la pràctica 1. És recomanable fer la instal·lació abans de la sessió 1, perquè PyTorch tarda a baixar.

```bash
python3.12 -m venv .venv            # Ubuntu 24.04 ja porta Python 3.12 (paquet python3.12-venv)
source .venv/bin/activate
pip install --upgrade pip

# Opció A: sense GPU NVIDIA (la majoria dels portàtils)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Opció B: amb GPU NVIDIA i el controlador instal·lat (l'ordre nvidia-smi funciona)
pip install torch                   # en Linux, el paquet de PyPI ja porta CUDA; baixa diversos GB

pip install -r codi/requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

- Si l'opció B no detecta la GPU, cal triar la versió de CUDA en el selector de [pytorch.org](https://pytorch.org/get-started/locally/).
- Si l'equip no té Python 3.12, una alternativa és [uv](https://docs.astral.sh/uv/): `uv venv --python 3.12 .venv`. És l'eina que s'ha usat en l'equip del professor, però és una eina nova per als alumnes [DECIDIR si s'explica].
- **VS Code:** extensions *Python* i *Jupyter* de Microsoft. Cal triar l'intèrpret `.venv` (*Python: Select Interpreter*) i el mateix nucli en els *notebooks* (*Select Kernel*).
- **Tests amb pytest en VS Code:** panell *Testing* (icona del matràs) > *Configure Python Tests* > *pytest* > carpeta `codi`. També es poden llançar des del terminal amb `pytest -v`. La pràctica 1 ho explicarà amb captures.

Entorn del professor (comprovat), en `../venv-pia`, **fora** del repositori perquè Zensical no el recórrega: Python 3.12.14, torch 2.16.0+cpu, matplotlib 3.11.2, pytest 9.2.0, ipykernel 7.4.0 i zensical 0.1.6 (només per a la web).

## Hiperparàmetres

Van tots en `config.py`. La configuració de classe està pensada perquè l'entrenament càpia en una sessió d'una hora.

| Hiperparàmetre | Ràpid (classe) | Per a millorar (tarda més) | Efecte |
|---|---|---|---|
| `block_size` (context) | 64 | 128 – 256 | Quants caràcters anteriors veu el model. Més context, més coherència, però el cost de l'atenció creix amb el quadrat. |
| `batch_size` | 32 | 64 | Exemples per pas. Gradients més estables i passos més lents. |
| `n_embd` | 128 | 192 – 384 | Dimensió de cada vector. Més capacitat. |
| `n_layer` / `n_head` | 4 / 4 | 6 / 6 | Profunditat i caps d'atenció. `n_embd` ha de ser divisible per `n_head`. |
| `dropout` | 0,1 | 0,2 | Contra el sobreajust en models més grans. |
| `learning_rate` | 1e-3 | 3e-4 | Amb models grans convé baixar-la. |
| `max_iters` | 3000 | 10 000 o més | Passos d'entrenament. |
| `eval_interval` / `eval_iters` | 300 / 50 | 500 / 200 | Cada quant s'avalua i amb quants lots. |
| `seed` | 1337 | — | Llavor aleatòria. |

**Mesura amb el codi definitiu** (`python train.py`, Ryzen 5 5625U, 6 nuclis, 16 GB, sense GPU, torch 2.16.0+cpu):

| Model | Paràmetres | Temps total (3000 passos) | Temps per pas | Pèrdua de validació inicial → final |
|---|---|---|---|---|
| Bigrama | 9.604 | 5 s | 2 ms | 4,587 → 2,497 |
| GPT (classe) | 825.186 | 7,7 min | 154 ms | 4,654 → 1,510 |
| GPT, context 128 (nivell mitjà de la p4) | 833.378 | 17,6 min | 351 ms | 4,587 → 1,417 |

La pèrdua inicial del GPT (4,65) és lleugerament superior a $\ln 98 = 4{,}585$, perquè els pesos inicials no són exactament zero. Els temps inclouen les avaluacions periòdiques.

**Comparació de configuracions** (script de prova previ, 2 o 8 minuts d'entrenament cadascuna):

| Configuració | Paràmetres | Temps per iteració | Pèrdua de validació |
|---|---|---|---|
| Dimensió 64, context 64, lot 32 | 0,22 M | 87 ms | 1,88 després de 2 min |
| **Dimensió 128, context 64, lot 32 (classe)** | 0,83 M | 140–147 ms | 1,84 després de 2 min; **1,51 després de 8 min** (3256 iteracions) |
| Dimensió 128, context 128, lot 32 | 0,83 M | 328 ms | 2,13 després de 2 min |
| Dimensió 128, context 128, lot 64 (configuració inicial antiga) | 0,83 M | 706 ms | 2,31 després de 2 min; 3000 iteracions ≈ 35 min |

Els temps varien d'un equip a un altre i amb la càrrega del sistema. [MESURAR] en un portàtil d'alumne abans de la sessió 3.

## Normes tècniques d'aquesta unitat

- Python 3.12 i PyTorch.
- El Transformer es construeix amb peces bàsiques (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`).
  No uses `nn.Transformer`, `nn.MultiheadAttention` ni la biblioteca `transformers`.
- Tria el dispositiu automàticament: CUDA, després MPS i, si no, CPU. Tot ha de funcionar en CPU.
- Fixa la llavor aleatòria i comenta les dimensions dels tensors: `# (B, T, C)`.
- Els hiperparàmetres van junts en `config.py`.
- Tests amb `pytest`.
- No puges a Git els pesos del model (`*.pt`).

## Comprovacions d'aquesta unitat

- La pèrdua inicial és aproximadament `ln(mida_del_vocabulari)`. Amb el corpus actual, $\ln 98 \approx 4{,}58$.
- El model pot sobreajustar un sol lot menut. Si no ho fa, hi ha un error.
- Canviar un token futur no altera les prediccions anteriors (màscara causal).

## Codi previst

```text
codi/
  requirements.txt          Dependències                     (fet)
  download_corpus.py        Baixa i neteja el corpus         (fet)
  config.py                 Hiperparàmetres  (fet)
  tokenizer.py              Text <-> números  (fet)
  data.py                   Lots d'entrenament i validació  (fet)
  model.py                  Bigrama i GPT  (fet)
  train.py                  Entrenament, punts de control i registre de pèrdues  (fet)
  generate.py               Generació de text  (fet)
  test_model.py             Comprovacions d'aquesta unitat (pytest)  (fet)
  p1-entorn-i-tokens.ipynb  Notebooks de les pràctiques
  p2-bigrames.ipynb
  p3-gpt.ipynb
  p4-generar-text.ipynb
dades/
  README.md                 Font i llicència                 (fet)
  corpus.txt                Corpus net                        (fet)
```

Ordre de creació: `config` > `tokenizer` > `data` > bigrama i `train` mínim > atenció > GPT > `train` complet (tornar a mesurar) > `generate` > *notebooks*. Els tests de `test_model.py` s'escriuen al mateix temps que cada peça.

## Avaluació

### Lliurament

Un PDF per pràctica amb captures de pantalla, en Aules. Data límit de totes les pràctiques: **dijous 7 de gener de 2027**. Cada captura:

1. **Es pot identificar.** S'hi ha de veure el nom d'usuari de l'equip, en el *prompt* del terminal o en la primera cel·la del *notebook* (`import getpass; print(getpass.getuser())`).
2. **Porta 1–3 línies d'explicació** sota la captura: què mostra i per què el resultat és correcte o raonable.

La pràctica de cada sessió indicarà quines captures s'han de lliurar en cada nivell.

### Pes de cada pràctica

| Pràctica | Pes |
|---|---|
| p1. Entorn, corpus i tokens | 15 % |
| p2. El model de bigrames | 25 % |
| p3. Entrenar el GPT | 30 % |
| p4. Corbes i generació | 30 % |

Pes de la unitat en la nota del mòdul: [OMPLIR].

### Rúbrica (cada pràctica, sobre 10)

| Criteri | 0 | Parcial | Complet |
|---|---|---|---|
| **Comprovacions del nivell bàsic** (4 p.) | Falten captures o els resultats no són correctes | Hi ha totes les captures, però algun resultat no correspon al que s'esperava i no s'explica (2 p.) | Totes les captures i els resultats esperats: tests en verd, pèrdua inicial ≈ 4,58, el model aprén… (4 p.) |
| **Interpretació** (3 p.) | Sense explicacions, o explicacions copiades de l'enunciat | Explica què es veu, però no per què (1,5 p.) | Relaciona el resultat amb el concepte dels apunts (per exemple, per què la pèrdua inicial és $\ln V$) (3 p.) |
| **Experimentació** (2 p.) | Només el nivell bàsic | Nivell mitjà fet i comentat (1 p.) | Nivell d'ampliació fet i comentat (2 p.) |
| **Presentació** (1 p.) | Captures il·legibles o sense identificar | Llegibles, però desordenades o sense títol (0,5 p.) | Ordenades, llegibles, identificades i amb títol (1 p.) |

Equivalència orientativa: el nivell bàsic ben fet i ben explicat arriba a un 8. El mitjà arriba a un 9 i l'ampliació, a un 10.

Una captura que no es pot identificar o que és idèntica a la d'un altre alumne no puntua.
