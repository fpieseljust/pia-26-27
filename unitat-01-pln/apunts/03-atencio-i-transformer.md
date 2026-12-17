# 3. Atenció i el bloc Transformer

## Objectius

En acabar aquest apunt sabràs:

- Explicar per què el bigrama no és suficient i què aporta l'atenció.
- Calcular l'atenció amb consultes, claus i valors, i aplicar la màscara causal.
- Muntar el GPT complet amb peces bàsiques: atenció multicap, MLP, connexions residuals, normalització i *embeddings* de posició.
- Comptar els paràmetres del model i mirar dins d'un model entrenat.

## Idea clau

L'**atenció** permet que cada posició del text **reculla informació de les posicions anteriors**, i que decidisca ella mateixa a quines fa més cas. Un GPT és una pila de blocs, i cadascun alterna dues coses: **comunicar-se** amb les altres posicions (atenció) i **pensar** en cada posició per separat (MLP).

## Explicació

### 3.1 El límit del bigrama

Per a predir què ve després de `La barrac`, el bigrama només veu la `c`. No sap que abans hi havia `barra`. Per a escriure paraules i frases, el model ha de poder mirar **tot el context anterior**. Però hi ha una condició: **mai el futur**, perquè quan generem el futur encara no existeix.

### 3.2 Primera idea: la mitjana del passat

**Intuïció.** La manera més senzilla de reunir el passat és fer la mitjana dels vectors de les posicions anteriors, incloent-hi l'actual.

Un **vector** és una llista de números, per exemple $(1, 10)$. Una **matriu** és una taula de números amb files i columnes. Ací cada fila de la matriu $x$ és el vector d'una posició del text.

**Exemple numèric.** Tres posicions, cadascuna amb un vector de 2 números:

$$
x = \begin{pmatrix} 1 & 10 \\ 3 & 20 \\ 8 & 0 \end{pmatrix}
$$

- La posició 1 només es veu a ella mateixa: $(1, 10)$.
- La posició 2 fa la mitjana de les dues primeres: $(2, 15)$.
- La posició 3 fa la mitjana de les tres: $(4, 10)$.

**El truc de la matriu triangular.** Aquestes mitjanes es poden calcular totes de colp amb un **producte de matrius** i una matriu de pesos **triangular inferior** (amb zeros damunt de la diagonal).

El **producte de matrius** $W x$ (en Python, `W @ x`) funciona així: cada fila del resultat es calcula multiplicant els números d'una fila de $W$ pels de cada columna de $x$, un a un, i sumant. Per exemple, si la fila 2 dels pesos és $(0{,}5;\ 0{,}5;\ 0)$, el primer número de la fila 2 del resultat és:

$$
0{,}5 \cdot 1 + 0{,}5 \cdot 3 + 0 \cdot 8 = 2
$$

És a dir, la mitjana de les dues primeres posicions. Els pesos diuen **quant compta cada posició** en la mitjana.

En el codi, `torch.tril` crea la matriu triangular inferior. `tril.sum(dim=1, keepdim=True)` suma cada fila (1, 2 i 3 uns) i, amb `keepdim=True`, el resultat conserva forma de columna `(3, 1)`; així podem dividir cada fila pel seu total:

```python
import torch

x = torch.tensor([[1.0, 10.0], [3.0, 20.0], [8.0, 0.0]])
tril = torch.tril(torch.ones(3, 3))
print(tril)
weights = tril / tril.sum(dim=1, keepdim=True)
print(weights)
print(weights @ x)
```

```text
tensor([[1., 0., 0.],
        [1., 1., 0.],
        [1., 1., 1.]])
tensor([[1.0000, 0.0000, 0.0000],
        [0.5000, 0.5000, 0.0000],
        [0.3333, 0.3333, 0.3333]])
tensor([[ 1., 10.],
        [ 2., 15.],
        [ 4., 10.]])
```

Els zeros de damunt de la diagonal impedeixen mirar el futur. El problema és que tots els caràcters anteriors pesen igual. Ens agradaria que cada posició decidira quins li interessen més.

### 3.3 Atenció: consultes, claus i valors

**Intuïció.** Pensa en una biblioteca:

- La **consulta** (*query*, $Q$) és el que busques: «sóc una vocal, què hi ha just abans de mi?».
- La **clau** (*key*, $K$) és l'etiqueta de cada llibre: «sóc una consonant, i estic en la posició anterior».
- El **valor** (*value*, $V$) és el contingut que t'emportes si el llibre t'interessa.

Cada posició calcula els seus tres vectors $q$, $k$ i $v$ amb tres capes lineals (`nn.Linear`). Una **capa lineal** és l'equivalent a una `Dense` de Keras sense activació: multiplica el vector d'entrada per una matriu de pesos que s'aprén i, opcionalment, hi suma un vector de **biaix** (*bias*). Ací posem `bias=False`: només la matriu.

L'**afinitat** entre dues posicions és el **producte escalar** (*dot product*) $q \cdot k$: es multipliquen els números de les dues llistes un a un i se sumen. Per exemple, amb $q = (1, 2)$ i $k = (3, 1)$:

$$
q \cdot k = 1 \cdot 3 + 2 \cdot 1 = 5
$$

Si els dos vectors apunten en la mateixa direcció (números grans amb el mateix signe en els mateixos llocs), el resultat és gran; si no tenen res a veure, és prop de 0 o negatiu.

**Exemple numèric.** Imagina que les afinitats entre 3 posicions ja estan calculades. Primer posem $-\infty$ (menys infinit, un número més xicotet que qualsevol altre) en el futur; després apliquem *softmax* per files (apunt 2, secció 2.3). `masked_fill(condició, valor)` posa `valor` en totes les caselles on la condició és certa; ací, on la matriu triangular `tril` té un 0, és a dir, en el futur:

```python
scores = torch.tensor([[0.9, 0.2, 0.4],
                       [0.1, 1.2, 0.3],
                       [0.5, 0.5, 2.0]])
masked = scores.masked_fill(tril == 0, float("-inf"))
print(masked)
print(torch.softmax(masked, dim=-1))
```

```text
tensor([[0.9000,   -inf,   -inf],
        [0.1000, 1.2000,   -inf],
        [0.5000, 0.5000, 2.0000]])
tensor([[1.0000, 0.0000, 0.0000],
        [0.2497, 0.7503, 0.0000],
        [0.1543, 0.1543, 0.6914]])
```

La *softmax* calcula $e$ elevat a cada número (apunt 2). Com que $e^{-\infty} = 0$ (elevar $e$ a un número molt negatiu dona un resultat quasi 0), el futur rep pes 0. La resta de pesos sumen 1, però ara **no són iguals**: la posició 3 fa més cas d'ella mateixa (0,69), perquè hi té més afinitat. Aquests pesos depenen del text i el model aprén a calcular-los.

**Fórmula.** L'atenció (*attention*) d'un cap és:

$$
\text{Atenció}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V
$$

- $Q$, $K$ i $V$: matrius amb una fila per posició (les $q$, les $k$ i les $v$ de totes les posicions juntes).
- $K^\top$: la **transposada** de $K$, és a dir, $K$ amb les files convertides en columnes. Per exemple, la transposada de $\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$ és $\begin{pmatrix} 1 & 3 \\ 2 & 4 \end{pmatrix}$. La fem servir perquè $QK^\top$ calcule el producte escalar de cada $q$ amb cada $k$.
- $QK^\top$: les afinitats entre totes les parelles de posicions, en una matriu $T \times T$ ($T$ = nombre de posicions).
- $d_k$: la dimensió (quantitat de números) dels vectors $q$ i $k$. En el nostre model, 32.
- $\sqrt{d_k}$: l'**arrel quadrada** de $d_k$, el número que multiplicat per ell mateix dona $d_k$ ($\sqrt{32} \approx 5{,}66$). Dividir per ella evita que les afinitats siguen massa grans. Si ho foren, la *softmax* donaria quasi tot el pes a una sola posició i el model aprendria malament.
- $M$: la **màscara causal** (*causal mask*). Val 0 en el passat i $-\infty$ en el futur.
- Multiplicar per $V$: cada posició rep la mitjana **ponderada** dels valors. Una mitjana ponderada és una mitjana en què cada element compta segons el seu pes: amb pesos $0{,}25$ i $0{,}75$ i valors 4 i 8, dona $0{,}25 \cdot 4 + 0{,}75 \cdot 8 = 7$.

### 3.4 Un cap d'atenció en codi

```python
class Head(nn.Module):
    """Un cap d'atenció causal: cada posició mira només les anteriors."""

    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Matriu triangular inferior de uns: la màscara causal.
        # És un "buffer": es guarda amb el model, però no s'entrena.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
        self.last_weights = None  # últims pesos d'atenció, per a poder-los dibuixar

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        k = self.key(x)                                                     # (B, T, H)
        q = self.query(x)                                                   # (B, T, H)
        # Afinitat entre cada parell de posicions, escalada per sqrt(H)
        scores = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5              # (B, T, T)
        # Màscara causal: les posicions futures reben -infinit
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # (B, T, T)
        weights = F.softmax(scores, dim=-1)                                 # (B, T, T)
        self.last_weights = weights.detach()
        weights = self.dropout(weights)
        v = self.value(x)                                                   # (B, T, H)
        return weights @ v                                                  # (B, T, H)
```

Les lletres dels comentaris de forma són:

| Lletra | Significat | Valor en classe |
|---|---|---|
| `B` | nombre de fragments del lot (*batch*) | 32 |
| `T` | nombre de posicions de cada fragment (*time*, temps) | fins a 64 |
| `C` | quantitat de números del vector de cada posició (*channels*, canals) | 128 |
| `H` | quantitat de números del vector de cada cap (*head size*) | 32 |

Alguns detalls del codi:

- `k.transpose(-2, -1)` és la transposada $K^\top$: intercanvia les dues últimes dimensions, de `(B, T, H)` a `(B, H, T)`. Els índexs negatius compten des del final: `-1` és l'última dimensió i `-2`, la penúltima.
- `k.shape[-1] ** -0.5` és $H^{-0{,}5} = 1/\sqrt{H}$. L'operador `**` és la potència en Python, i elevar a $-0{,}5$ és el mateix que dividir per l'arrel quadrada: $32^{-0{,}5} \approx 0{,}177$.
- `self.tril[:T, :T]` agafa només la part de la màscara que necessitem quan la seqüència és més curta que `block_size`.
- `register_buffer` guarda un tensor dins del model (es desa amb ell i es mou a la GPU amb ell), però no és un paràmetre: l'optimitzador no el canvia.
- `.detach()` fa una còpia que no participa en el càlcul dels gradients. La guardem només per a dibuixar-la.

```python
from model import Head

torch.manual_seed(1337)
head = Head(n_embd=128, head_size=32, block_size=64, dropout=0.0)
x = torch.randn(1, 8, 128)            # 1 seqüència, 8 posicions, vectors de 128
out = head(x)
print(out.shape, head.last_weights.shape)
```

```text
torch.Size([1, 8, 32]) torch.Size([1, 8, 8])
```

Cada posició ix amb un vector de 32 números (el que ha recollit del passat). La matriu de pesos és de $8 \times 8$, una fila per posició.

!!! note "*Dropout*"
    El *dropout* (*dropout*, «abandó») posa a zero, a l'atzar, una part dels valors durant l'entrenament (un 10 % amb `DROPOUT = 0.1`). Així el model no depén massa de cap connexió concreta i sobreajusta menys. Amb `model.eval()` es desactiva.

!!! tip "Comprovació de la unitat: la màscara causal"
    Si canviem un caràcter de la posició 10, les prediccions de les posicions 0 a 9 **no** poden canviar. Ho comprova `test_causal_mask_future_does_not_change_past` de [test_model.py](../codi/test_model.py). Si esborres la línia de `masked_fill`, aquest test falla. Sense la màscara, el model faria trampa: veuria el caràcter que ha de predir, la pèrdua d'entrenament seria baixíssima i, en canvi, generaria text sense sentit.

### 3.5 Atenció multicap

Un sol cap només pot buscar una cosa alhora. Amb diversos caps en paral·lel, l'**atenció multicap** (*multi-head attention*), cadascun pot especialitzar-se: un mira el caràcter anterior, un altre on comença la paraula…

Amb `N_EMBD = 128` i `N_HEAD = 4`, cada cap treballa amb $128 / 4 = 32$ dimensions. Després ajuntem els 4 resultats (32 × 4 = 128) i els passem per una capa lineal final (`proj`, de *projection*, projecció). `torch.cat(..., dim=-1)` (de *concatenate*, encadenar) posa els tensors un al costat de l'altre en l'última dimensió: 4 tensors `(B, T, 32)` donen un tensor `(B, T, 128)`.

```python
class MultiHeadAttention(nn.Module):
    """Diversos caps d'atenció en paral·lel; els resultats s'ajunten."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([head(x) for head in self.heads], dim=-1)          # (B, T, C)
        return self.dropout(self.proj(out))                                 # (B, T, C)
```

`nn.ModuleList` és una llista de capes que PyTorch reconeix: els seus paràmetres s'entrenen i es guarden amb el model. Amb una llista normal de Python no passaria.

### 3.6 La MLP: pensar en cada posició

Després de recollir informació, cada posició la processa **per separat** amb una xarxa densa de dues capes. És la MLP (*multilayer perceptron*, perceptró multicapa), que en Keras serien dues `Dense`. La capa del mig és 4 vegades més ampla (`4C` = 4 × 128 = 512 números).

Entre les dues capes hi ha l'activació **ReLU** (*Rectified Linear Unit*, unitat lineal rectificada): $\text{ReLU}(x) = \max(0, x)$. Deixa igual els números positius i canvia els negatius per 0. Per exemple, $[-2, 0, 3] \rightarrow [0, 0, 3]$. Sense una activació així, dues capes lineals seguides equivaldrien a una sola.

```python
class FeedForward(nn.Module):
    """Xarxa densa (MLP) que s'aplica a cada posició per separat."""

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),                                  # (B, T, 4C)
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),                                  # (B, T, C)
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
```

`nn.Sequential` funciona com `keras.Sequential`.

### 3.7 Connexions residuals i normalització

Amb diversos blocs un damunt de l'altre, el model és profund i costa d'entrenar. Dues peces ho arreglen.

**Connexió residual** (*residual connection*). En comptes de substituir `x`, cada part **hi suma** el seu resultat: `x = x + atenció(x)`.

- **Intuïció:** cada bloc fa una correcció xicoteta sobre el que ja hi havia, en compte de començar de zero.
- **Efecte:** els gradients (apunt 2, secció 2.6: en quina direcció i quant cal moure cada pes) poden arribar directament als primers blocs a través de les sumes. Sense aquestes sumes, en travessar molts blocs es farien molt xicotets i els primers blocs quasi no aprendrien.

**Normalització de capa** (*layer normalization*, LayerNorm). Abans de cada part, normalitza el vector de cada posició perquè tinga mitjana 0 i desviació típica 1. Després l'escala i el desplaça amb dos paràmetres que s'aprenen, $\gamma$ i $\beta$:

$$
\text{LN}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta
$$

- $\mu$ (lletra grega *mu*): la **mitjana** dels números del vector.
- $\sigma^2$ (*sigma* al quadrat): la **variància**, la mitjana de les distàncies a la mitjana elevades al quadrat. Mesura com d'escampats estan els números. La seua arrel, $\sigma$, és la **desviació típica**.
- $\varepsilon$ (*èpsilon*): un número molt xicotet (0,00001) que evita dividir per 0.
- $\gamma$ (*gamma*) i $\beta$ (*beta*): un factor d'escala i un desplaçament que el model aprén. Comencen valent 1 i 0.

**Exemple numèric.** Amb el vector $x = (2, 4, 6)$:

1. Mitjana: $\mu = (2 + 4 + 6) / 3 = 4$.
2. Variància: $\sigma^2 = \big((2-4)^2 + (4-4)^2 + (6-4)^2\big) / 3 = (4 + 0 + 4) / 3 = 2{,}6667$.
3. Arrel: $\sqrt{2{,}6667} \approx 1{,}633$.
4. Resultat: $\big((2-4),\ (4-4),\ (6-4)\big) / 1{,}633 = (-1{,}2247;\ 0;\ 1{,}2247)$.

És el que dona `nn.LayerNorm(3)` aplicada a `[[2.0, 4.0, 6.0]]` abans d'entrenar ($\gamma = 1$, $\beta = 0$). Així els números no creixen ni s'encongeixen d'un bloc a l'altre.

Les dues idees juntes formen el **bloc Transformer** (*Transformer block*):

```python
class Block(nn.Module):
    """Bloc Transformer: atenció (comunicació) + MLP (càlcul)."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.attention = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.feed_forward = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln1(x))                                 # (B, T, C)
        x = x + self.feed_forward(self.ln2(x))                              # (B, T, C)
        return x
```

El bloc rep un tensor `(B, T, C)` i en retorna un altre de la mateixa forma. Per això podem apilar-ne tants com vulguem.

### 3.8 On és cada caràcter: *embeddings* de posició

L'atenció, per si sola, no sap en quina posició està cada caràcter: per a ella, `ab` i `ba` serien semblants. Per a resoldre-ho, a cada token li sumem un segon vector que depén de la seua **posició**. És l'***embedding* de posició** (*position embedding*), una altra taula que també s'aprén:

```python
tok = self.token_embedding(idx)                                     # (B, T, C)
pos = self.position_embedding(torch.arange(T, device=idx.device))   # (T, C)
x = tok + pos                                                       # (B, T, C)
```

`torch.arange(T)` crea el tensor `[0, 1, 2, …, T-1]`: els números de posició. La taula `position_embedding` torna un vector per a cadascun.

La suma de `(B, T, C)` i `(T, C)` funciona per **difusió** (*broadcasting*), igual que en NumPy: quan a un tensor li falta una dimensió, PyTorch el repeteix per a omplir-la. Ací el mateix vector de posició se suma en els `B` fragments del lot.

### 3.9 El GPT complet

```mermaid
flowchart TB
    A["Tokens (B, T)"] --> B["Embedding de token (B, T, C)"]
    A --> C["Embedding de posició (T, C)"]
    B --> D(("+"))
    C --> D
    D --> E["Bloc 1: LayerNorm, atenció multicap (+), LayerNorm, MLP (+)"]
    E --> F["Bloc 2"]
    F --> G["Bloc 3"]
    G --> H["Bloc 4"]
    H --> I["LayerNorm final"]
    I --> J["Linear: logits (B, T, V)"]
    J --> K["Pèrdua (entropia creuada)"]
```

```python
class GPTLanguageModel(nn.Module):
    """Transformer només amb descodificador que prediu el caràcter següent."""

    def __init__(self, vocab_size: int, block_size: int, n_embd: int,
                 n_head: int, n_layer: int, dropout: float):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd ha de ser divisible per n_head")
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_final = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(init_weights)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(f"La seqüència té {T} tokens; el màxim és {self.block_size}")
        tok = self.token_embedding(idx)                                     # (B, T, C)
        pos = self.position_embedding(torch.arange(T, device=idx.device))   # (T, C)
        x = tok + pos                                                       # (B, T, C)
        x = self.blocks(x)                                                  # (B, T, C)
        x = self.ln_final(x)                                                # (B, T, C)
        logits = self.lm_head(x)                                            # (B, T, V)
        loss = None if targets is None else compute_loss(logits, targets)
        return logits, loss
```

En el diagrama i el codi, `V` és la mida del vocabulari (98 caràcters) i `ln_final` i `lm_head` són la LayerNorm final i la capa lineal de sortida (*language model head*, capçal del model de llenguatge). `nn.Sequential(*[...])`: l'asterisc desempaqueta la llista, de manera que cada bloc es passa com un argument separat.

Aquest model s'anomena «Transformer només amb descodificador» (*decoder-only Transformer*). El Transformer original tenia dues meitats, un codificador i un descodificador, però per a generar text n'hi ha prou amb la segona.

**Inicialització.** `self.apply(init_weights)` posa tots els pesos amb valors aleatoris xicotets (desviació típica 0,02, és a dir, la majoria entre −0,04 i 0,04). Així el model comença sense preferències. La pèrdua inicial del nostre GPT és 4,65, prou a prop de $\ln 98 = 4{,}585$.

### 3.10 Comptar paràmetres

Amb la configuració de classe ($V = 98$ caràcters del vocabulari, $C = 128$ números per vector, 4 caps, 4 blocs, context de 64 caràcters):

```python
from model import GPTLanguageModel, count_parameters

model = GPTLanguageModel(98, 64, 128, 4, 4, 0.1)
print(count_parameters(model))
for name, module in [("token_embedding", model.token_embedding),
                     ("position_embedding", model.position_embedding),
                     ("blocks[0]", model.blocks[0]),
                     ("blocks[0].attention", model.blocks[0].attention),
                     ("blocks[0].feed_forward", model.blocks[0].feed_forward),
                     ("ln_final", model.ln_final),
                     ("lm_head", model.lm_head)]:
    print(name, count_parameters(module))
```

```text
825186
token_embedding 12544
position_embedding 8192
blocks[0] 197888
blocks[0].attention 65664
blocks[0].feed_forward 131712
ln_final 256
lm_head 12642
```

| Peça | Càlcul | Paràmetres |
|---|---|---|
| *Embedding* de token | $98 \times 128$ | 12.544 |
| *Embedding* de posició | $64 \times 128$ | 8.192 |
| Atenció d'un bloc | $3 \times 128 \times 128$ ($Q$, $K$, $V$) $+ (128 \times 128 + 128)$ (`proj`) | 65.664 |
| MLP d'un bloc | $(128 \times 512 + 512) + (512 \times 128 + 128)$ | 131.712 |
| 2 LayerNorm d'un bloc | $2 \times (128 + 128)$ | 512 |
| **Un bloc** | | **197.888** |
| 4 blocs | $4 \times 197.888$ | 791.552 |
| LayerNorm final | $128 + 128$ | 256 |
| Capa de sortida | $128 \times 98 + 98$ | 12.642 |
| **Total** | | **825.186** |

Cada capa lineal té una matriu (entrades × eixides) més un biaix (un número per eixida); les de $Q$, $K$ i $V$ no tenen biaix. Cada LayerNorm té $\gamma$ i $\beta$, 128 números cadascun. Quasi tot el model està en els blocs, i dins de cada bloc, dos terços són de la MLP. El GPT té uns 86 vegades més paràmetres que el bigrama (9.604).

### 3.11 Mirar dins d'un model entrenat

Quan ja tens un model entrenat (`gpt.pt`, apunt 4), pots mirar a quines posicions fa cas un cap. Ací tens el primer cap del primer bloc llegint `La barraca`. En el codi, `torch.set_printoptions(precision=2, sci_mode=False)` mostra els números amb 2 decimals i sense notació científica, i `torch.topk(p, 5)` torna els 5 valors més grans de `p` (`.values`) i les seues posicions (`.indices`):

```python
from generate import load_model

model, tokenizer = load_model("gpt.pt", "cpu")
idx = torch.tensor([tokenizer.encode("La barraca")])
with torch.no_grad():
    logits, _ = model(idx)
weights = model.blocks[0].attention.heads[0].last_weights[0]   # (T, T)
torch.set_printoptions(precision=2, sci_mode=False)
print(weights)

p = torch.softmax(logits[0, -1], dim=-1)
top = torch.topk(p, 5)
print([(tokenizer.decode([i]), round(v.item(), 3)) for v, i in zip(top.values, top.indices)])
```

```text
tensor([[1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.93, 0.07, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.51, 0.41, 0.08, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.07, 0.21, 0.64, 0.07, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.02, 0.02, 0.29, 0.60, 0.07, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.06, 0.02, 0.06, 0.35, 0.43, 0.08, 0.00, 0.00, 0.00, 0.00],
        [0.02, 0.02, 0.03, 0.04, 0.30, 0.52, 0.07, 0.00, 0.00, 0.00],
        [0.01, 0.01, 0.01, 0.02, 0.04, 0.40, 0.44, 0.08, 0.00, 0.00],
        [0.01, 0.01, 0.01, 0.03, 0.01, 0.07, 0.41, 0.35, 0.10, 0.00],
        [0.01, 0.00, 0.01, 0.01, 0.01, 0.01, 0.05, 0.37, 0.46, 0.07]])
[(' ', 0.707), (',', 0.193), ('.', 0.05), (';', 0.018), ('d', 0.008)]
```

Com es llig:

- **Les files** són les posicions que miren (`L`, `a`, espai, `b`…) i **les columnes**, les posicions mirades.
- **Damunt de la diagonal** tot és 0: és la màscara causal.
- **Què ha après aquest cap:** mira sobretot els **dos caràcters anteriors** i quasi gens el caràcter actual (0,07 en la diagonal). Ha après una espècie de «bigrama ampliat».
- **La predicció** després de `La barraca`: espai (71 %), coma (19 %) o punt (5 %). El model «sap» que la paraula ha acabat.

**Quant de lluny mira cada cap?** Podem calcular, per a cada cap, la distància mitjana (en caràcters) a què fa cas, amb un fragment de 64 caràcters del corpus.

- `distance[i, j] = i - j`: quantes posicions enrere està la posició `j` vista des de la `i`. `[:, None]` i `[None, :]` afegeixen una dimensió perquè la resta funcione per difusió i done una taula $64 \times 64$.
- Multiplicar els pesos per la distància i sumar cada fila (`.sum(-1)`) dona la distància mitjana ponderada de cada posició.
- `[16:]` descarta les 16 primeres posicions, que encara no tenen gaire passat on mirar, i `.mean()` en fa la mitjana.

```python
from data import load_text
import config

text = load_text(config.DATA_PATH)
idx = torch.tensor([tokenizer.encode(text[1000:1064])])     # (1, 64)
with torch.no_grad():
    model(idx)
distance = torch.arange(64)[:, None] - torch.arange(64)[None, :]  # (T, T): quantes posicions enrere
for b, block in enumerate(model.blocks):
    print(b, [round((h.last_weights[0] * distance).sum(-1)[16:].mean().item(), 1)
              for h in block.attention.heads])
```

```text
0 [2.6, 3.8, 3.4, 2.8]
1 [4.8, 8.9, 5.5, 4.3]
2 [6.7, 6.3, 5.3, 5.5]
3 [9.4, 9.9, 10.5, 9.7]
```

Els caps del primer bloc miren uns 3 caràcters enrere: lletres de la mateixa paraula. Els de l'últim bloc miren uns 10: paraules anteriors. Cada bloc combina informació de més lluny que l'anterior.

Els teus números seran diferents, perquè depenen del teu entrenament.

## Errors freqüents

- **Oblidar la màscara causal.** La pèrdua d'entrenament baixa molt de pressa, però el model no sap generar. El test de la màscara ho detecta.
- **Aplicar la màscara després de la *softmax*.** Les files ja no sumen 1. La màscara va abans, amb $-\infty$.
- **`n_embd` no divisible per `n_head`.** Per exemple, 128 i 6. El model dona un `ValueError`.
- **Passar seqüències més llargues que `block_size`.** No hi ha *embedding* de posició per a elles. `generate` retalla el context per a evitar-ho.
- **Guardar capes en una llista normal de Python.** Els paràmetres no s'entrenen ni es guarden. Cal `nn.ModuleList` o `nn.Sequential`.
- **Oblidar l'escalat $1/\sqrt{d_k}$.** La *softmax* es concentra massa i l'entrenament va pitjor.

## Resum

- L'atenció permet que cada posició reculla informació del passat amb pesos que depenen del contingut.
- Cada posició té una consulta, una clau i un valor. Els pesos són $\text{softmax}(QK^\top/\sqrt{d_k})$ amb la màscara causal.
- La màscara causal impedeix mirar el futur, i es comprova canviant un token futur.
- Un bloc Transformer és: normalització, atenció i suma residual; després, normalització, MLP i suma residual.
- El GPT és: *embeddings* de token i posició, 4 blocs, normalització final i una capa lineal que dona els *logits*.
- La configuració de classe té 825.186 paràmetres, la majoria en les MLP.

## Autoavaluació

1. Per què el bigrama no pot completar bé `La barrac`?
2. Amb les afinitats `[0,0; 0,0]` per a la segona posició, quins pesos d'atenció dona la *softmax*?
3. Què passaria si traguérem la màscara causal i entrenàrem el model?
4. Si `N_EMBD = 192` i `N_HEAD = 6`, quina és la dimensió de cada cap?
5. Quants paràmetres té l'*embedding* de posició si `BLOCK_SIZE = 128` i `N_EMBD = 128`?
6. Per què sumem `x + atenció(x)` en comptes de substituir `x`?

??? success "Solucions"
    1. Perquè només veu l'última `c`, i després d'una `c` poden venir moltes lletres.
    2. $[0{,}5;\ 0{,}5]$: amb afinitats iguals, els pesos són iguals.
    3. El model veuria el caràcter que ha de predir. La pèrdua d'entrenament baixaria molt, però en generar (quan el futur no existeix) el text no tindria sentit.
    4. $192 / 6 = 32$.
    5. $128 \times 128 = 16.384$.
    6. És una connexió residual: el bloc només aporta una correcció, i els gradients arriben fàcilment als primers blocs. Fa que els models profunds s'entrenen bé.
