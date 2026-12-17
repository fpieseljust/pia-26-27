# 2. Predir el token següent

## Objectius

En acabar aquest apunt sabràs:

- Construir el model de llenguatge més senzill, el de bigrames.
- Interpretar *logits*, *softmax* i entropia creuada, i saber quina pèrdua esperar a l'inici.
- Escriure un model i un bucle d'entrenament en PyTorch, i comparar-los amb Keras.
- Generar text amb un model i comprovar que el model pot aprendre.

## Idea clau

El model rep tokens i retorna, per a cada posició, una puntuació per a cada possible token següent. L'entrenament ajusta els pesos perquè el token correcte tinga cada vegada més probabilitat. La pèrdua mesura com de sorprès queda el model en veure el token correcte.

## Explicació

### 2.1 El model de bigrames

**Intuïció.** La manera més senzilla de predir el caràcter següent és mirar **només l'últim caràcter**. Un **bigrama** (*bigram*) és un parell de caràcters seguits. Si comptem quins parells apareixen en el corpus, ja tenim un model.

**Exemple amb dades reals.** En el corpus hi ha 19.664 lletres `q`, i **totes** van seguides de `u`. Després d'una `a` hi ha més varietat:

| Després de `a` ve… | espai | `s` | `n` | `r` | `b` |
|---|---|---|---|---|---|
| Vegades (de 278.719) | 81.189 | 30.818 | 28.516 | 25.864 | 20.902 |
| Probabilitat | 0,29 | 0,11 | 0,10 | 0,09 | 0,08 |

Un model de bigrames és una taula de $98 \times 98$: la fila de cada caràcter conté les probabilitats del caràcter següent. En comptes de comptar, deixarem que el model **aprenga** aquesta taula a poc a poc, corregint-se a si mateix. Aquest mecanisme s'anomena descens de gradient i l'explicarem en la secció 2.6. És el mateix que farem servir per al GPT.

### 2.2 *Embeddings*: una taula que s'aprén

Els **pesos** (*weights*) o **paràmetres** (*parameters*) d'un model són els números que l'entrenament va ajustant. Al principi són valors a l'atzar i, al final, contenen el que el model ha après.

Una capa d'*embedding* (*embedding*, «incrustació») és una taula de pesos: rep un número de token i retorna la fila corresponent. En el bigrama, la taula té 98 files (una per token actual) i 98 columnes (una puntuació per a cada possible token següent).

```python
import torch
from model import BigramLanguageModel

torch.manual_seed(1337)
model = BigramLanguageModel(98)
print(model.token_embedding.weight.shape)
logits, loss = model(xb, yb)   # xb, yb: el lot de 4x8 de l'apunt 1
print(logits.shape, loss)
```

```text
torch.Size([98, 98])
torch.Size([4, 8, 98]) tensor(4.5835, grad_fn=<NllLossBackward0>)
```

La forma `(4, 8, 98)` és `(B, T, V)`: B = 4 fragments, T = 8 posicions per fragment i V = 98 puntuacions per posició, una per cada token del vocabulari. La resta de la secció explica què és aquest 4,5835. L'afegit `grad_fn=<NllLossBackward0>` només indica que PyTorch recorda d'on ve aquest número, per a poder calcular-ne després els gradients.

### 2.3 *Logits* i *softmax*

Les puntuacions que trau el model s'anomenen ***logits***. Poden ser qualsevol número real, positiu o negatiu. Per a convertir-les en probabilitats (positives i que sumen 1) fem servir la funció ***softmax***.

**Exemple.** Tres tokens amb *logits* `[2,0; 1,0; 0,1]`:

```python
logits = torch.tensor([2.0, 1.0, 0.1])
p = torch.softmax(logits, dim=0)
print(p, p.sum())
```

```text
tensor([0.6590, 0.2424, 0.0986]) tensor(1.0000)
```

**L'exponencial.** El número $e$ és una constant matemàtica que val aproximadament 2,718, com $\pi$ val 3,1416. L'**exponencial** de $x$ és $e^x$, és a dir, $e$ elevat a $x$. Té dues propietats que ens interessen:

- Sempre dona un número **positiu**, encara que $x$ siga negatiu: $e^{-2} \approx 0{,}135$.
- Conserva l'ordre: si $x$ és més gran, $e^x$ també.

**Pas a pas.** Amb els *logits* `[2,0; 1,0; 0,1]`:

| | Token 1 | Token 2 | Token 3 | Total |
|---|---|---|---|---|
| *Logit* $z$ | 2,0 | 1,0 | 0,1 | |
| Exponencial $e^z$ | 7,389 | 2,718 | 1,105 | 11,213 |
| Probabilitat $e^z / \text{total}$ | 0,659 | 0,242 | 0,099 | 1 |

**Fórmula.** Per a cada token $i$:

$$
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

- $z_i$ és el *logit* del token $i$.
- $\sum_j$ (la lletra grega sigma majúscula) vol dir «suma per a tots els tokens $j$».
- Dividir pel total fa que les probabilitats sumen 1.

El *logit* més gran rep la probabilitat més gran, però els altres no queden a zero. En el codi, `torch.softmax(logits, dim=0)` aplica la *softmax* al llarg de la dimensió 0, que és l'única que té aquest tensor.

### 2.4 La pèrdua: entropia creuada

**Intuïció.** Si el model dona probabilitat alta al token correcte, la pèrdua ha de ser xicoteta. Si li dona probabilitat baixa, ha de ser gran.

**El logaritme.** El logaritme natural, $\ln x$, és l'operació contrària de l'exponencial: respon a la pregunta «a quin número cal elevar $e$ per a obtindre $x$?». Per exemple, $\ln e = 1$ perquè $e^1 = e$, i $\ln 1 = 0$ perquè $e^0 = 1$. Per a probabilitats, que estan entre 0 i 1, el logaritme és negatiu. Per això li canviem el signe i fem servir $-\ln p$, que és positiu:

| Probabilitat $p$ del token correcte | 1 | 0,5 | 0,1 | 0,01 |
|---|---|---|---|---|
| $-\ln p$ (pèrdua) | 0 | 0,693 | 2,303 | 4,605 |

Si el model encerta del tot ($p = 1$), la pèrdua és 0. Com més xicoteta és la probabilitat del token correcte, més gran és la pèrdua.

**Exemple.** Amb les probabilitats d'abans:

- Si el token correcte és el primer ($p = 0{,}659$): pèrdua $-\ln 0{,}659 = 0{,}417$. Poca sorpresa.
- Si el correcte és el tercer ($p = 0{,}099$): pèrdua $-\ln 0{,}099 = 2{,}317$. Molta sorpresa.

**Fórmula.** L'entropia creuada (*cross-entropy*) és la mitjana, sobre totes les posicions, de menys el logaritme de la probabilitat del token correcte:

$$
\text{pèrdua} = -\frac{1}{N}\sum_{n=1}^{N} \ln p_{\text{correcte},\,n}
$$

- $N$ és el nombre de prediccions. En un lot de forma `(B, T)` n'hi ha $N = B \times T$.
- $p_{\text{correcte},\,n}$ és la probabilitat que el model ha donat al token correcte en la predicció número $n$.
- $\frac{1}{N}\sum$ és la mitjana: sumem totes les pèrdues i dividim per $N$.

**Quina pèrdua esperem al principi?** Al començament el model no sap res, i el més raonable és que done la mateixa probabilitat a tots els 98 tokens: $p = 1/98 \approx 0{,}0102$. Llavors:

$$
-\ln \frac{1}{98} = \ln 98 \approx 4{,}585
$$

El nostre model ha donat **4,5835**. Concorda, i per això inicialitzem els pesos amb valors molt xicotets: perquè no preferisca cap token.

!!! tip "Comprovació de la unitat"
    La pèrdua inicial ha de ser aproximadament $\ln(\text{mida del vocabulari})$. Si dona molt més (per exemple, 6 o 7), el model comença «convençut» de coses falses i l'entrenament costarà més. Si dona molt menys, hi ha un error: possiblement el model està veient la resposta.

En PyTorch la calcula `F.cross_entropy` (`F` és el nom curt del mòdul `torch.nn.functional`, que té funcions com aquesta). Espera una taula amb una fila per predicció. Per això, amb `.view`, convertim els *logits* de forma `(B, T, V)` en una taula `(B·T, V)`, i els objectius de forma `(B, T)` en una llista `(B·T,)`. `view` canvia la forma d'un tensor sense canviar-ne les dades:

```python
def compute_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Entropia creuada entre les prediccions i els tokens correctes."""
    B, T, V = logits.shape
    # cross_entropy vol una fila per predicció: ajuntem B i T
    return F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
```

!!! note "*softmax* ja està inclosa"
    `F.cross_entropy` rep els *logits* i aplica la *softmax* per dins. No li passes probabilitats. En Keras és l'equivalent de `SparseCategoricalCrossentropy(from_logits=True)`.

### 2.5 De Keras a PyTorch (II): el model

En Keras defineixes les capes i Keras les connecta. En PyTorch, un model és una classe que hereta de **`nn.Module`**:

1. En `__init__` crees les capes.
2. En `forward` escrius què passa amb les dades.

| Keras | PyTorch |
|---|---|
| `keras.Model` / `Sequential` | classe que hereta de `nn.Module` |
| `layers.Embedding(V, D)` | `nn.Embedding(V, D)` |
| `layers.Dense(n)` | `nn.Linear(entrades, n)` (cal dir les entrades) |
| `model(x)` o `model.predict(x)` | `model(x)`, que crida `forward` |
| `model.summary()` | `print(model)` i comptar paràmetres |

Aquest és el bigrama de [model.py](../codi/model.py):

```python
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.block_size = None  # no té límit de context: només mira l'últim token
        self.token_embedding = nn.Embedding(vocab_size, vocab_size)
        self.apply(init_weights)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        # idx i targets: (B, T)
        logits = self.token_embedding(idx)                                  # (B, T, V)
        loss = None if targets is None else compute_loss(logits, targets)
        return logits, loss
```

Què vol dir cada part:

- **`idx`** (de *index*, índex): els tokens d'entrada, de forma `(B, T)`.
- **`targets`** (objectius): els tokens que el model hauria de predir. És la `y` de l'apunt 1.
- **`super().__init__()`**: prepara la part comuna de tots els models de PyTorch. Ha d'anar sempre al principi.
- **`self.apply(init_weights)`**: aplica la funció `init_weights` a totes les capes. Aquesta funció posa valors inicials molt xicotets als pesos. Ja hem vist per què en la secció 2.4: així la pèrdua inicial és $\ln V$.
- **Què retorna:** `forward` retorna els *logits* i, si li passem els objectius, també la pèrdua. Quan generem text no hi ha objectius, i la pèrdua és `None` (el valor buit de Python).

### 2.6 De Keras a PyTorch (III): el bucle d'entrenament

En Keras, una crida a `fit()` ho fa tot. Aquest fragment és només per a comparar (no s'executa en aquesta unitat):

```python
# Keras (comparació)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
model.fit(x, y, epochs=10, batch_size=32)
```

Abans de veure el bucle de PyTorch, cal entendre com aprén el model.

**Intuïció: baixar una muntanya amb boira.** Imagina que estàs en una muntanya amb tanta boira que no veus el camí. Per a baixar, toques el terra amb el peu, notes cap on fa pendent i fas una passa cap avall. Repeteixes fins a arribar a la vall. En el nostre cas:

- La **muntanya** és la pèrdua: volem arribar al punt més baix.
- La **posició** són els pesos del model.
- El **pendent** és el **gradient** (*gradient*): per a cada pes, indica si la pèrdua puja o baixa quan l'augmentem, i com de ràpid.
- La **passa** és canviar cada pes una mica en la direcció contrària al gradient, és a dir, costa avall. Això és el **descens de gradient** (*gradient descent*).
- La **llargària de la passa** és la **taxa d'aprenentatge** (*learning rate*, abreviada `lr`).

**Exemple numèric.** Un model amb un sol pes $w$, que val 1, i una pèrdua $(w - 3)^2$. La pèrdua és mínima, 0, quan $w = 3$.

```python
w = torch.tensor(1.0, requires_grad=True)   # requires_grad: PyTorch en calcularà el gradient
loss = (w - 3) ** 2
loss.backward()                             # calcula el gradient de la pèrdua respecte de w
print(loss.item(), w.grad.item())
lr = 0.1
print(w.item() - lr * w.grad.item())        # una passa de descens de gradient
```

```text
4.0 -4.0
1.4
```

- La pèrdua val $(1 - 3)^2 = 4$.
- El gradient és $-4$. El signe negatiu vol dir que, si augmentem $w$, la pèrdua baixa.
- Fem una passa contrària al gradient: $w_\text{nou} = 1 - 0{,}1 \cdot (-4) = 1{,}4$. Ens hem acostat a 3.

**Fórmula.** Per a cada pes:

$$
w_\text{nou} = w - \text{lr} \cdot \text{gradient}
$$

- Si `lr` és **massa xicoteta**, el model aprén molt a poc a poc.
- Si és **massa gran**, fa passes tan llargues que es passa de la vall i no baixa.

El model de bigrames té 9.604 pesos, i el GPT en tindrà més de 800.000, però la idea és la mateixa: `loss.backward()` calcula el gradient de tots els pesos alhora (*autograd*, càlcul automàtic de gradients) i l'optimitzador mou tots els pesos.

`.item()` converteix un tensor que només té un número en un número normal de Python.

En PyTorch escrius tu el bucle. Així veus exactament què passa en cada pas:

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for step in range(max_iters):
    x, y = get_batch(train_data, batch_size, block_size)   # 1. un lot nou   (B, T)
    _, loss = model(x, y)                                  # 2. predir i mesurar la pèrdua
    optimizer.zero_grad(set_to_none=True)                  # 3. esborrar els gradients antics
    loss.backward()                                        # 4. calcular els gradients nous
    optimizer.step()                                       # 5. moure els pesos
```

- **`lr=1e-3`** és la taxa d'aprenentatge. `1e-3` és notació científica: $1 \times 10^{-3} = 0{,}001$. De la mateixa manera, `1e-1` = 0,1 i `1e-2` = 0,01.
- **Optimitzador** (*optimizer*): aplica el descens de gradient a tots els pesos. AdamW és una versió millorada que adapta la llargària de la passa de cada pes. És una variant d'Adam, el que ja coneixes de Keras.
- **`max_iters`, `batch_size`, `block_size`**: nombre de passos d'entrenament, fragments per lot (B) i longitud de cada fragment (T).
- **`zero_grad`**: PyTorch **acumula** els gradients. Si no els esborres, se sumen als del pas anterior.

### 2.7 Avaluar sense entrenar

Una pèrdua d'un sol lot és sorollosa: canvia molt d'un lot a un altre, perquè cada lot té fragments diferents triats a l'atzar. Per a mesurar bé, fem la mitjana de molts lots, i ho fem tant amb les dades d'entrenament com amb les de validació. Ho fa `estimate_loss` de [train.py](../codi/train.py):

```python
@torch.no_grad()
def estimate_loss(model, splits, eval_iters, batch_size, block_size, device):
    was_training = model.training
    model.eval()  # sense dropout mentre mesurem
    result = {}
    for name, data in splits.items():
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device)
            _, loss = model(x, y)
            losses[i] = loss.item()
        result[name] = losses.mean().item()
    model.train(was_training)
    return result
```

- `@torch.no_grad()` és un **decorador**: una línia amb `@` damunt d'una funció que en modifica el comportament. Aquest indica que dins de la funció no calen gradients. Així va més ràpid i gasta menys memòria.
- `model.eval()` posa el model en mode d'avaluació, i `model.train()` el torna al mode d'entrenament. Això afecta capes com el *dropout*, que veurem en l'apunt 3.

### 2.8 Entrenar el bigrama

L'script [train.py](../codi/train.py) junta totes les peces: les dades, el model, el bucle, l'avaluació i el punt de control (*checkpoint*). El punt de control és un fitxer amb l'extensió `.pt` (de PyTorch) que guarda els pesos. També guarda les pèrdues en un fitxer CSV (*Comma-Separated Values*, valors separats per comes): un text amb una fila per mesura que es pot obrir amb un full de càlcul o amb pandas.

```bash
python train.py --model bigram
```

```text
Model: bigram | paràmetres: 9,604 | dispositiu: cpu
Vocabulari: 98 caràcters | pèrdua inicial esperada ln(V) = 4.5850
Tokens d'entrenament: 2,266,567 | de validació: 251,841
pas     0 | entrenament 4.5871 | validació 4.5871 |    0.1 s  (guardat)
pas   300 | entrenament 4.1499 | validació 4.1512 |    0.6 s  (guardat)
pas   600 | entrenament 3.7710 | validació 3.7725 |    1.1 s  (guardat)
pas   900 | entrenament 3.4495 | validació 3.4539 |    1.6 s  (guardat)
pas  1200 | entrenament 3.1851 | validació 3.1926 |    2.1 s  (guardat)
pas  1500 | entrenament 2.9820 | validació 2.9851 |    2.6 s  (guardat)
pas  1800 | entrenament 2.8231 | validació 2.8248 |    3.0 s  (guardat)
pas  2100 | entrenament 2.6981 | validació 2.7036 |    3.5 s  (guardat)
pas  2400 | entrenament 2.6088 | validació 2.6159 |    4.0 s  (guardat)
pas  2700 | entrenament 2.5403 | validació 2.5439 |    4.5 s  (guardat)
pas  3000 | entrenament 2.4896 | validació 2.4968 |    5.0 s  (guardat)

Temps total: 0.1 min (2 ms per pas)
Millor pèrdua de validació: 2.4968 -> bigram.pt
Pèrdues guardades en losses-bigram.csv
```

Com s'interpreta:

- **Paràmetres:** 9.604, és a dir, $98 \times 98$, la taula sencera. Els números grans ixen amb comes (`9,604`) perquè Python fa servir el format anglés.
- **Pèrdua:** baixa de 4,59 a 2,50 en 5 segons. Les pèrdues d'entrenament i validació són quasi iguals: un model tan senzill no pot memoritzar el text.
- **Ritme:** encara baixava al final. Amb més passos, millora una mica més (prova `--max-iters 10000`).

Els valors exactes poden variar una mica en el teu equip.

### 2.9 Generar text

**Intuïció.** Per a generar, partim d'un token i repetim:

1. Obtenim els *logits* de l'última posició.
2. Els convertim en probabilitats amb *softmax*.
3. **Triem a l'atzar** un token segons aquestes probabilitats. Això és el **mostreig** (*sampling*).
4. L'afegim al final i tornem a començar.

Triar a l'atzar, i no sempre el més probable, fa que el text siga variat. `torch.multinomial` tria un índex amb les probabilitats indicades. Per exemple, amb probabilitats `[0,66; 0,24; 0,10]` trau el token 0 en el 66 % dels casos, el token 1 en el 24 % i el token 2 en el 10 %.

En el codi:

- `logits[:, -1, :]` es queda amb l'última posició de cada fragment. En la dimensió T, `-1` vol dir «l'últim», i `:` vol dir «tots».
- `torch.cat` ajunta el token nou al final de la seqüència. `dim=1` indica que l'ajunta en la dimensió T. El resultat té una posició més: `(B, T+1)`.

Aquesta és una versió simplificada de la funció `generate` de [model.py](../codi/model.py). La versió completa afig la temperatura i el *top-k*, que veurem en l'apunt 4.

```python
@torch.no_grad()
def generate(model, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        logits, _ = model(idx)                              # (B, T, V)
        logits = logits[:, -1, :]                           # (B, V): només l'última posició
        probs = F.softmax(logits, dim=-1)                   # (B, V)
        idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
        idx = torch.cat((idx, idx_next), dim=1)             # (B, T+1)
    return idx
```

Amb el bigrama entrenat:

```bash
python generate.py --checkpoint bigram.pt --tokens 100
```

```text

Qu udi..
Eu ha do crnfergopacimuxh?K«xcu Wò'UgornÁJ7Oysab5Íya ega y(ptuñó llosis ho eq dyecòuérad!îT
```

Ja apareixen espais, majúscules després del punt i síl·labes que sonen a castellà («llosis», «ega y»). Però com que només mira un caràcter, el model no pot formar paraules. Aquest serà el nostre **model de referència**: el GPT ho haurà de fer molt millor.

### 2.10 Comprovar que el model pot aprendre: sobreajustar un lot

**Intuïció.** Si entrenem moltes vegades amb **un sol lot menut**, un model que funciona bé l'ha de quasi memoritzar. Si la pèrdua no baixa, hi ha un error en el model o en el bucle. És una comprovació ràpida que convé fer sempre abans d'un entrenament llarg.

```python
torch.manual_seed(1337)
model = BigramLanguageModel(98)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-1)
xs, ys = get_batch(train_data, 4, 8)
for step in range(301):
    _, loss = model(xs, ys)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(step, round(loss.item(), 4))
```

```text
0 4.5891
100 0.8301
200 0.8193
300 0.8152
```

La pèrdua baixa molt, però s'estanca en 0,82 i no arriba a 0. És un error? No: és una limitació del bigrama. Dins d'aquest lot, alguns caràcters van seguits de caràcters diferents. En aquest lot, l'espai va seguit de `s`, `h`, `b` i `m`, i la `a`, de `n`, `b`, `r` i espai. Un model que només mira l'últim caràcter no pot encertar sempre. El GPT, que mira tot el context, sí que memoritza el lot: ho comprova el test `test_gpt_overfits_one_small_batch` de [test_model.py](../codi/test_model.py).

## Errors freqüents

- **Oblidar `optimizer.zero_grad()`.** Els gradients s'acumulen i l'entrenament es torna inestable.
- **Passar probabilitats a `F.cross_entropy`.** Espera *logits*; la *softmax* ja la fa per dins.
- **Formes de `cross_entropy`.** Amb `(B, T, V)` dona error: cal convertir-ho a `(B*T, V)` i els objectius a `(B*T,)`.
- **Pèrdua inicial molt diferent de 4,58.** Revisa la inicialització o si el model veu la resposta.
- **Avaluar sense `torch.no_grad()` ni `model.eval()`.** Funciona, però va més lent i, en el GPT, el *dropout* altera la mesura.
- **Pensar que la pèrdua d'un lot és la del model.** És sorollosa: fes la mitjana de molts lots.

## Resum

- El bigrama prediu el caràcter següent mirant només l'actual. És una taula $V \times V$ que s'aprén.
- Els *logits* es converteixen en probabilitats amb *softmax*.
- L'entropia creuada mesura la sorpresa davant del token correcte. Al principi val $\ln V \approx 4{,}585$.
- En PyTorch, el model és una classe `nn.Module` amb `forward`, i el bucle es repeteix: lot, pèrdua, `zero_grad`, `backward`, `step`.
- Per a generar se suma un token cada vegada, triat a l'atzar segons les probabilitats.
- Sobreajustar un lot menut és una prova ràpida que el model pot aprendre.

## Autoavaluació

1. Si el vocabulari tinguera 65 caràcters, quina pèrdua inicial esperaries?
2. Un model dona probabilitat 0,5 al token correcte. Quina és la pèrdua en aquesta posició?
3. Quines són les cinc línies del bucle d'entrenament en PyTorch, i què fa cadascuna?
4. Per què el bigrama no pot arribar a pèrdua 0 ni amb un sol lot?
5. Per a què servixen `model.eval()` i `@torch.no_grad()` en `estimate_loss`?

??? success "Solucions"
    1. $\ln 65 \approx 4{,}17$.
    2. $-\ln 0{,}5 \approx 0{,}693$.
    3. `get_batch` (lot nou), `model(x, y)` (prediccions i pèrdua), `zero_grad` (esborrar gradients), `backward` (calcular gradients) i `step` (moure els pesos).
    4. Perquè un mateix caràcter pot anar seguit de caràcters diferents dins del lot, i el bigrama només mira l'últim caràcter.
    5. `eval()` desactiva el *dropout* i `no_grad()` evita calcular gradients. Així la mesura és fiable i ràpida.
