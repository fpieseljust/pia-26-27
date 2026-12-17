# 1. Del text als números

## Objectius

En acabar aquest apunt sabràs:

- Què fa un model de llenguatge i què **no** fa.
- Crear i inspeccionar tensors de PyTorch, partint del que ja saps de NumPy i Keras.
- Convertir un text en una seqüència de números (tokens) i tornar-lo a text.
- Preparar els lots d'entrenament i validació que farà servir el model.

## Idea clau

Un model de llenguatge només fa una cosa: **mirar un tros de text i donar la probabilitat de cada possible caràcter següent**. Per a fer-ho, el text s'ha de convertir en números, i aquests números s'agrupen en lots.

## Explicació

Tots els exemples d'aquest apunt s'executen des de la carpeta `codi/`, en un terminal amb `python` o en un *notebook*.

### 1.1 Què és un model de llenguatge

**Intuïció.** El teclat del mòbil t'ofereix la paraula següent mentre escrius. Un model de llenguatge (*language model*) fa el mateix: rep un text i estima què ve després.

**Exemple.** El nostre corpus comença així:

```text
Desperezóse la inmensa vega bajo el resplandor azulado del amanecer, ...
```

Si el model veu `Desperezóse la inmensa veg`, hauria de donar una probabilitat alta a `a` i molt baixa a `x`. Si triem un caràcter, l'afegim al text i repetim, el model **genera** text nou, caràcter a caràcter.

En aquesta unitat construirem un model de tipus GPT (*Generative Pre-trained Transformer*) que treballa amb caràcters. L'entrenarem des de zero amb novel·les de Blasco Ibáñez.

!!! warning "Què NO serà el nostre model"
    No serà un assistent com ChatGPT. Aprendrà a **imitar l'estil** del corpus: paraules, puntuació, diàlegs… Però no raonarà, no contestarà preguntes i inventarà paraules. Els assistents fan servir la mateixa idea, però amb milers de milions de paràmetres, molt més text i passos d'entrenament addicionals.

### 1.2 El camí complet

Aquesta és la cadena que construirem al llarg de la unitat. Si encara no l'has llegit, comença per l'[apunt 0](00-peces-d-un-transformer.md), que presenta totes les peces d'un Transformer:

```mermaid
flowchart LR
    A["Text<br/>'La barraca'"] --> B["Tokens<br/>[33, 47, 1, ...]"]
    B --> C["Model<br/>(bigrama o GPT)"]
    C --> D["Probabilitats del<br/>caràcter següent"]
    D --> E["Triar un caràcter<br/>(mostreig)"]
    E -->|"s'afig al text"| B
```

Aquest apunt cobreix els dos primers passos: del text als tokens, i dels tokens als lots.

### 1.3 De Keras a PyTorch (I): tensors

En Keras quasi no toques els tensors: li passes arrays de NumPy a `fit()` i ell fa la resta. En PyTorch, en canvi, treballaràs directament amb **tensors** (*tensors*): arrays de números com els de NumPy, amb dues diferències:

- **Poden anar a la GPU** (*Graphics Processing Unit*, unitat de processament gràfic). És el xip de la targeta gràfica: fa milers de càlculs xicotets alhora i per això entrena molt més ràpid que la CPU (*Central Processing Unit*, el processador principal de l'ordinador).
- **Recorden les operacions que s'hi han fet.** Això permet a PyTorch calcular automàticament els gradients: per a cada número del model, en quina direcció cal canviar-lo perquè el model s'equivoque menys. Ho veurem amb detall en l'apunt 2.

| Concepte | NumPy | PyTorch |
|---|---|---|
| Crear | `np.array([[1, 2], [3, 4]])` | `torch.tensor([[1, 2], [3, 4]])` |
| Forma | `a.shape` | `a.shape` (o `a.size()`) |
| Tipus | `a.dtype` | `a.dtype` |
| Zeros | `np.zeros((2, 3))` | `torch.zeros(2, 3)` |
| Producte de matrius | `a @ b` | `a @ b` |
| Convertir | — | `a.numpy()` / `torch.from_numpy(x)` |
| Dispositiu | — | `a.to("cuda")` / `a.device` |

- La **forma** (*shape*) diu quants elements hi ha en cada dimensió. Una matriu de 2 files i 3 columnes té forma `(2, 3)`.
- El **tipus** (*dtype*, *data type*) diu quina mena de números guarda: enters o decimals, i amb quants bits.
- El **dispositiu** (*device*) diu on és el tensor: en la CPU o en la GPU.

```python
import torch

a = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(a)
print(a.shape, a.dtype)
print(torch.zeros(2, 3).dtype)
print(a.float().mean())
print(a.numpy())
```

```text
tensor([[1, 2, 3],
        [4, 5, 6]])
torch.Size([2, 3]) torch.int64
torch.float32
tensor(3.5000)
[[1 2 3]
 [4 5 6]]
```

Fixa't en dos detalls:

- Els enters són `int64` per defecte: números enters (*integer*) guardats amb 64 bits. Un bit és un 0 o un 1; amb 64 bits caben enters fins a uns 9 trilions. És el tipus que farem servir per als tokens. PyTorch també l'anomena `torch.long`.
- `torch.zeros` crea decimals `float32`: números amb decimals (*floating point*, coma flotant) guardats amb 32 bits.
- `mean()` calcula la mitjana i només funciona amb decimals; per això primer convertim amb `.float()`. La mitjana de 1, 2, 3, 4, 5 i 6 és $21 / 6 = 3{,}5$.

!!! tip "Comenta les formes"
    Quasi tots els errors en PyTorch són de formes que no encaixen. En el codi de la unitat, cada línia important porta un comentari amb la forma del tensor. Per exemple, `# (B, T)` vol dir «tensor de dues dimensions, amb B files i T columnes». Les lletres són abreviatures que es repeteixen en tot el codi:

    | Lletra | Significat | Valor en classe |
    |---|---|---|
    | `B` | nombre de fragments en un lot (*batch*) | 32 |
    | `T` | longitud de cada fragment, en tokens (*time*, perquè els tokens van un darrere de l'altre com en el temps) | 64 |
    | `C` | nombre de números del vector de cada token (*channels*, canals) | 128 |
    | `V` | mida del vocabulari (*vocabulary*) | 98 |
    | `H` | nombre de números de cada cap d'atenció (*head*) | 32 |

    Les anirem explicant quan apareguen. Fes servir aquests comentaris també en el teu codi.

### 1.4 El corpus

Un corpus (*corpus*) és el conjunt de textos amb què s'entrena el model. El nostre conté set obres de Vicente Blasco Ibáñez, ambientades a València i escrites en castellà: *La barraca*, *Cañas y barro*, *Arroz y tartana*, *Flor de mayo*, *Entre naranjos*, *Cuentos valencianos* i *La condenada*.

- **Per què aquestes obres?** L'autor va morir el 1928 i les obres ja són de domini públic. A més, n'hi ha prou text (2,5 MB) i el vocabulari és xicotet.
- **D'on venen?** Del Projecte Gutenberg. Hem llevat portades, índexs i notes perquè només quede la narració. Ho explica [dades/README.md](../dades/README.md) i ho fa l'script [download_corpus.py](../codi/download_corpus.py).

```python
from data import load_text
import config

text = load_text(config.DATA_PATH)
print(len(text))
print(text[:300])
```

```text
2518408
Desperezóse la inmensa vega bajo el resplandor azulado del amanecer, ancha faja de luz que asomaba por la parte del Mediterráneo.
Los últimos ruiseñores, cansados de animar con sus trinos aquella noche de otoño, que por lo tibio de su ambiente parecía de primavera, lanzaban el gorjeo final como si l
```

Són 2.518.408 caràcters: més de dos milions i mig d'exemples per a aprendre.

### 1.5 Vocabulari i tokens

**Intuïció.** El model no entén lletres, només números. Per això donem un número a cada caràcter diferent. Cada unitat de text que el model tracta s'anomena **token** (*token*), i el conjunt de tokens possibles és el **vocabulari** (*vocabulary*).

**Exemple menut.** Amb el text `banana`:

| Caràcter | `a` | `b` | `n` |
|---|---|---|---|
| Número | 0 | 1 | 2 |

Llavors `nana` es codifica com `[2, 0, 2, 0]`, i `[1, 0, 2, 0]` es descodifica com `bana`.

**Codi.** Així és [tokenizer.py](../codi/tokenizer.py):

```python
class CharTokenizer:
    """Cada caràcter diferent del text rep un número (el seu identificador)."""

    def __init__(self, text: str):
        # El vocabulari són els caràcters diferents, en ordre
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        # Dos diccionaris: de caràcter a número i de número a caràcter
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, text: str) -> list[int]:
        """Converteix un text en una llista de números."""
        unknown = sorted(set(text) - set(self.stoi))
        if unknown:
            raise ValueError(f"Caràcters que no són en el vocabulari: {unknown}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids) -> str:
        """Converteix una llista de números (o un tensor 1D) en text."""
        return "".join(self.itos[int(i)] for i in ids)
```

`stoi` vol dir *string to integer* (de text a enter), i `itos`, al revés.

```python
from tokenizer import CharTokenizer

small = CharTokenizer("banana")
print(small.chars, small.stoi, small.encode("nana"), small.decode([1, 0, 2, 0]))

tokenizer = CharTokenizer(text)
print(tokenizer.vocab_size)
print(repr("".join(tokenizer.chars)))
ids = tokenizer.encode("La barraca")
print(ids)
print(tokenizer.decode(ids))
```

```text
['a', 'b', 'n'] {'a': 0, 'b': 1, 'n': 2} [2, 0, 2, 0] bana
98
"\n !'(),-./012345789:;?ABCDEFGHIJKLMNOPQRSTUVWXYabcdefghijklmnopqrstuvwxyz¡«»¿ÁÉÍÓÚàáäèéëíîñòóôùúü—"
[33, 47, 1, 48, 47, 64, 64, 47, 49, 47]
La barraca
```

El nostre vocabulari té **98 caràcters**: el salt de línia `\n`, l'espai, la puntuació, les xifres, les lletres i les vocals amb accent. Recorda aquest número, perquè tornarà a eixir.

!!! note "Per què caràcters i no paraules?"
    Amb caràcters el vocabulari és xicotet (98) i el model mai no troba un símbol desconegut. Amb paraules, el vocabulari tindria desenes de milers d'entrades. Els models grans fan servir una via intermèdia: trossos de paraula, amb BPE (*Byte Pair Encoding*). La veurem com a ampliació.

### 1.6 Entrenament i validació

Codifiquem el corpus sencer i el guardem en un tensor d'una dimensió: una llista llarguíssima de números, un per caràcter. Fem servir el tipus `torch.long` (el mateix que `int64`), perquè els tokens són enters:

```python
import torch
from data import split_data

data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
print(data.shape, data.dtype)
print(data[:20])
train_data, val_data = split_data(data, 0.9)
print(len(train_data), len(val_data))
```

```text
torch.Size([2518408]) torch.int64
tensor([25, 51, 65, 62, 51, 64, 51, 72, 92, 65, 51,  1, 58, 47,  1, 55, 60, 59,
        51, 60])
2266567 251841
```

`torch.Size([2518408])` vol dir que el tensor té una sola dimensió amb 2.518.408 elements. Els 20 primers números són «Desperezóse la inmen»: 25 és la `D`, 51 la `e`, 1 l'espai…

Separem un 10 % per a **validació** (*validation*): és text que el model no veurà mai durant l'entrenament. Si el model va bé amb aquest text, vol dir que ha après regularitats del llenguatge i no que ha memoritzat el text d'entrenament.

La divisió la fa [data.py](../codi/data.py):

```python
def split_data(data: torch.Tensor, train_fraction: float):
    """Divideix la seqüència en dues parts: entrenament (principi) i validació (final)."""
    n = int(train_fraction * len(data))
    return data[:n], data[n:]
```

Agafem el **final** del corpus, no línies soltes triades a l'atzar. Si triàrem línies a l'atzar, el model podria veure el principi d'un paràgraf en l'entrenament i el final en la validació, i la mesura seria massa optimista.

### 1.7 Lots: entrades i objectius

**Intuïció.** No donem al model el corpus sencer de colp. Li donem fragments curts de longitud fixa, que anomenem **context** (*context* o *block size*). Cada fragment amaga diversos exemples, perquè en cada posició el model ha de predir el caràcter següent.

**Exemple.** Amb els 8 primers caràcters del corpus tenim 8 exemples:

```python
block_size = 8
x = train_data[:block_size]
y = train_data[1:block_size + 1]
for t in range(block_size):
    print(repr(tokenizer.decode(x[:t + 1])), "->", repr(tokenizer.decode([y[t]])))
```

```text
'D' -> 'e'
'De' -> 's'
'Des' -> 'p'
'Desp' -> 'e'
'Despe' -> 'r'
'Desper' -> 'e'
'Despere' -> 'z'
'Desperez' -> 'ó'
```

`y` és la mateixa seqüència que `x`, però desplaçada una posició. Així el model aprén a predir amb contextos d'1 fins a 8 caràcters.

**Lots.** Per a aprofitar millor l'ordinador, entrenem amb molts fragments alhora. Aquest grup de fragments és un **lot** (*batch*). Amb lots de 4 fragments de 8 tokens, `x` i `y` tenen forma `(B, T) = (4, 8)`:

- `B`: nombre de fragments en el lot (*batch*).
- `T`: longitud de cada fragment (*time*).

La funció `get_batch` de [data.py](../codi/data.py) fa tres coses:

1. `torch.randint(n, (B,))` tria B posicions inicials a l'atzar entre 0 i `n − 1`. La forma `(B,)` vol dir «un tensor d'una dimensió amb B números».
2. Per a cada posició talla un fragment de T tokens per a `x`, i el mateix desplaçat una posició per a `y`.
3. `torch.stack` apila els B fragments, un damunt de l'altre, en un tensor de forma `(B, T)`. `.to(device)` el porta a la CPU o a la GPU.

```python
def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device="cpu"):
    starts = torch.randint(len(data) - block_size, (batch_size,))           # (B,)
    x = torch.stack([data[i:i + block_size] for i in starts])               # (B, T)
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])       # (B, T)
    return x.to(device), y.to(device)
```

```python
from data import get_batch

torch.manual_seed(1337)
xb, yb = get_batch(train_data, batch_size=4, block_size=8)
print(xb.shape, yb.shape)
print(xb)
print(yb)
for i in range(4):
    print(repr(tokenizer.decode(xb[i])), repr(tokenizer.decode(yb[i])))
```

```text
torch.Size([4, 8]) torch.Size([4, 8])
tensor([[61,  6,  1, 51, 60,  1, 58, 47],
        [61, 59, 48, 64, 51,  1, 50, 51],
        [61, 60, 65, 21,  1, 76, 37, 51],
        [65,  1, 55, 48, 47,  1, 54, 47]])
tensor([[ 6,  1, 51, 60,  1, 58, 47,  1],
        [59, 48, 64, 51,  1, 50, 51,  1],
        [60, 65, 21,  1, 76, 37, 51, 65],
        [ 1, 55, 48, 47,  1, 54, 47, 49]])
'o, en la' ', en la '
'ombre de' 'mbre de '
'ons? ¿Pe' 'ns? ¿Pes'
's iba ha' ' iba hac'
```

Un sol lot de 4×8 conté 32 exemples de predicció.

!!! note "Llavor aleatòria"
    `torch.manual_seed(1337)` fixa la llavor aleatòria (*random seed*), de manera que cada vegada que executes el codi ixen els mateixos fragments. Sense aquesta línia, la teua eixida seria diferent. En equips diferents, o amb versions diferents de PyTorch, els números poden variar una mica.

### 1.8 La configuració

Tots els valors que es poden canviar estan junts en [config.py](../codi/config.py). Per exemple:

```python
BLOCK_SIZE = 64           # context: caràcters anteriors que veu el model. Millor: 128-256
BATCH_SIZE = 32           # seqüències per pas. Millor: 64
```

També hi ha la funció que tria el dispositiu:

- **`cuda`:** una GPU de NVIDIA. CUDA (*Compute Unified Device Architecture*) és el sistema de NVIDIA per a fer càlculs generals amb les seues targetes gràfiques.
- **`mps`:** la GPU dels Mac d'Apple. MPS són les sigles de *Metal Performance Shaders*.
- **`cpu`:** si no hi ha cap de les dues anteriors, el processador normal.

```python
def get_device() -> str:
    """Tria el millor dispositiu disponible: CUDA, després MPS i, si no, CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
```

```python
print(config.get_device())
```

```text
cpu
```

En un portàtil sense GPU ix `cpu`. Tot el codi de la unitat funciona en CPU.

## Errors freqüents

- **Codificar un caràcter que no és en el vocabulari.** Per exemple, `tokenizer.encode("50 €")` dona un `ValueError`, perquè `€` no apareix en el corpus.
- **Confondre `x` i `y`.** `y` no és un text diferent: és `x` desplaçat una posició.
- **Barrejar entrenament i validació.** Si el text de validació també s'usa per a entrenar, la pèrdua de validació deixa de servir per a detectar problemes.
- **Oblidar el tipus.** Els tokens han de ser enters (`torch.long`). Si hi poses decimals, la capa d'*embedding* que veurem en l'apunt 2 donarà error.
- **Confondre B i T.** `x.shape == (4, 8)` vol dir 4 fragments de 8 caràcters, no al revés.

## Resum

- Un model de llenguatge dona la probabilitat de cada caràcter següent. Per a generar text, se'n tria un i es repeteix.
- Els tensors de PyTorch són com els arrays de NumPy, però poden anar a la GPU i calcular gradients.
- El tokenitzador per caràcters dona un número a cada caràcter diferent. El nostre vocabulari té 98 caràcters.
- El 10 % final del corpus es reserva per a validació.
- Un lot té forma `(B, T)`, i l'objectiu `y` és l'entrada `x` desplaçada una posició.

## Autoavaluació

1. Quin tipus de dada té un tensor creat amb `torch.tensor([1, 2, 3])`? I amb `torch.tensor([1.0, 2.0])`?
2. Amb el tokenitzador de `banana`, com es codifica `abba`?
3. Un lot té forma `(32, 64)`. Quants exemples de predicció conté?
4. Per què la validació és el final del corpus i no unes línies triades a l'atzar?
5. Mira la llista dels 98 caràcters. Què passa si fas `tokenizer.encode("Año 1966")`? I amb `"Año 2025"`?

??? success "Solucions"
    1. `torch.int64` i `torch.float32`.
    2. `[0, 1, 1, 0]`.
    3. $32 \times 64 = 2048$ exemples.
    4. Perquè el text de validació ha de ser realment nou per al model. Amb línies soltes, part del context de validació apareixeria en l'entrenament.
    5. `"Año 1966"` dona l'error `Caràcters que no són en el vocabulari: ['6']`: la xifra 6 no apareix mai en el corpus. En canvi, `"Año 2025"` funciona i dona `[22, 90, 61, 1, 12, 10, 12, 15]`. El vocabulari depén del corpus, no de l'idioma.
