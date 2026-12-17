# 4. Entrenar bé i generar text

## Objectius

En acabar aquest apunt sabràs:

- Entrenar el GPT, llegir les corbes de pèrdua i detectar el sobreajust.
- Guardar i carregar punts de control.
- Canviar els hiperparàmetres per a obtindre millors resultats, i saber quant costa.
- Controlar la generació amb la temperatura i el *top-k*.
- Explicar els límits, els biaixos, les llicències i el consum del model.

## Idea clau

Entrenar bé vol dir mirar **sempre** la pèrdua de validació: és l'única que diu si el model generalitza. Quan generem, la temperatura i el *top-k* decideixen el punt entre text **previsible** i text **variat**.

## Explicació

### 4.1 Entrenar el GPT

Amb la configuració de classe ([config.py](../codi/config.py)), des de la carpeta `codi/`:

```bash
python train.py
```

```text
Model: gpt | paràmetres: 825,186 | dispositiu: cpu
Vocabulari: 98 caràcters | pèrdua inicial esperada ln(V) = 4.5850
Tokens d'entrenament: 2,266,567 | de validació: 251,841
pas     0 | entrenament 4.6551 | validació 4.6544 |    3.3 s  (guardat)
pas   300 | entrenament 2.0499 | validació 2.0693 |   49.3 s  (guardat)
pas   600 | entrenament 1.8236 | validació 1.8611 |   95.1 s  (guardat)
pas   900 | entrenament 1.7113 | validació 1.7518 |  140.7 s  (guardat)
pas  1200 | entrenament 1.6375 | validació 1.6880 |  187.3 s  (guardat)
pas  1500 | entrenament 1.5832 | validació 1.6329 |  233.4 s  (guardat)
pas  1800 | entrenament 1.5344 | validació 1.5945 |  278.9 s  (guardat)
pas  2100 | entrenament 1.5075 | validació 1.5727 |  324.7 s  (guardat)
pas  2400 | entrenament 1.4868 | validació 1.5487 |  370.0 s  (guardat)
pas  2700 | entrenament 1.4584 | validació 1.5216 |  415.8 s  (guardat)
pas  3000 | entrenament 1.4326 | validació 1.5096 |  460.9 s  (guardat)

Temps total: 7.7 min (154 ms per pas)
Millor pèrdua de validació: 1.5096 -> gpt.pt
Pèrdues guardades en losses-gpt.csv

--- Mostra ---

--¡Mí, y en saltar!
Las ropas, a cerra estaba en éxpanto, la ademasia inquierte; y bajudaba impulso, á la mano de gustocupardos la luz para velencia y entre los cómo; pero «chicamente, amuso trotarés, es trabajones.
«Se que la crea a compañero, comendo el de la plazul, extroso sonriban de algo, cerr
```

Aquesta eixida és d'un portàtil amb un processador AMD Ryzen 5 5625U, sense GPU (targeta gràfica). En el teu equip el temps pot ser diferent. Mentre entrena, pots continuar treballant en el *notebook*.

Com s'interpreta:

- **Inici:** 4,65, prop de $\ln 98$. Correcte.
- **Final:** la validació baixa fins a 1,51, molt per davall del bigrama (2,50).
- **La mostra:** el text ja té diàlegs amb guió, signes `¡ !` i `« »`, paraules reals («ropas», «impulso», «compañero», «la luz») i paraules inventades amb aparença castellana («gustocupardos»). Ha après molt de l'estil, però no el significat.

### 4.2 Corbes de pèrdua

El fitxer `losses-gpt.csv` guarda les pèrdues. Un fitxer CSV (*comma-separated values*, valors separats per comes) és una taula de text: una línia per fila i les columnes separades per comes. Ací les columnes són `step` (pas), `train` (entrenament), `val` (validació) i `seconds` (segons). Les podem dibuixar amb matplotlib; `csv.DictReader` llig cada fila com un diccionari amb el nom de la columna com a clau:

```python
import csv
import matplotlib.pyplot as plt
import config

def read_losses(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    steps = [int(r["step"]) for r in rows]
    return steps, [float(r["train"]) for r in rows], [float(r["val"]) for r in rows]

fig, ax = plt.subplots(figsize=(8, 4.5))
for kind, color in [("gpt", "tab:blue"), ("bigram", "tab:orange")]:
    steps, train, val = read_losses(config.CODE_DIR / f"losses-{kind}.csv")
    ax.plot(steps, train, color=color, label=f"{kind}: entrenament")
    ax.plot(steps, val, color=color, linestyle="--", label=f"{kind}: validació")
ax.axhline(4.585, color="gray", linewidth=0.8, linestyle=":", label="ln(98) = 4,585")
ax.set_xlabel("pas d'entrenament")
ax.set_ylabel("pèrdua (entropia creuada)")
ax.set_title("Corbes de pèrdua: bigrama i GPT")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()
```

![Corbes de pèrdua del bigrama i del GPT durant 3000 passos. Les dues comencen prop de 4,585. El GPT baixa ràpidament fins a 1,5 i el bigrama, lentament fins a 2,5. En cada model, la corba d'entrenament i la de validació quasi coincideixen.](../img/corbes-entrenament.png)

Què hi veiem:

- **El GPT aprén molt més** i més de pressa que el bigrama: en 300 passos ja està en 2,05.
- **Entrenament i validació van quasi junts.** La validació és una mica més alta (1,51 enfront d'1,43), cosa normal: no hi ha sobreajust.
- **Les corbes encara baixen al final.** Amb més passos, el model milloraria una mica més.

### 4.3 Sobreajust

El **sobreajust** (*overfitting*) es produeix quan el model **memoritza** les dades d'entrenament en compte d'aprendre'n les regularitats. Es detecta perquè la pèrdua d'entrenament continua baixant, però la de validació **puja**.

**Exemple real.** Entrenem el mateix GPT, sense *dropout*, amb només **20.000 caràcters** d'entrenament, unes 8 pàgines de novel·la:

```python
import torch
import config
from data import get_batch, load_text, split_data
from model import GPTLanguageModel
from tokenizer import CharTokenizer
from train import estimate_loss

torch.manual_seed(config.SEED)
text = load_text(config.DATA_PATH)
tokenizer = CharTokenizer(text)
data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
train_data, val_data = split_data(data, config.TRAIN_FRACTION)
small_train = train_data[:20_000]   # només 20.000 caràcters!
splits = {"train": small_train, "val": val_data}

model = GPTLanguageModel(tokenizer.vocab_size, config.BLOCK_SIZE, config.N_EMBD,
                         config.N_HEAD, config.N_LAYER, dropout=0.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
for step in range(2001):
    if step % 250 == 0:
        losses = estimate_loss(model, splits, config.EVAL_ITERS, config.BATCH_SIZE,
                               config.BLOCK_SIZE, "cpu")
        print(f"pas {step:4d} | entrenament {losses['train']:.4f} | validació {losses['val']:.4f}")
    x, y = get_batch(small_train, config.BATCH_SIZE, config.BLOCK_SIZE)
    _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
```

```text
pas    0 | entrenament 4.6554 | validació 4.6544
pas  250 | entrenament 1.9436 | validació 2.1744
pas  500 | entrenament 1.2472 | validació 2.2766
pas  750 | entrenament 0.5795 | validació 2.9684
pas 1000 | entrenament 0.3118 | validació 3.6923
pas 1250 | entrenament 0.2537 | validació 4.0120
pas 1500 | entrenament 0.2269 | validació 4.2164
pas 1750 | entrenament 0.2127 | validació 4.3109
pas 2000 | entrenament 0.2074 | validació 4.4945
```

A partir del pas 250, la pèrdua d'entrenament continua baixant fins a 0,21: el model memoritza els 20.000 caràcters. En canvi, la de validació puja fins a 4,49, quasi tan malament com al principi. **El millor model era el del pas 250.**

Què es pot fer contra el sobreajust:

- **Més dades.** És la solució més efectiva. Amb el corpus sencer (2,3 milions de caràcters) no hem tingut sobreajust.
- ***Dropout*.** Desconnecta, a l'atzar, una part de les neurones durant l'entrenament (`DROPOUT`; apunt 3, secció 3.4).
- **Un model més xicotet.** Amb menys capacitat, el model no pot memoritzar.
- **Quedar-se amb el millor punt de control** segons la validació. És el que fa `train.py`, que es veu en el missatge `(guardat)`.

### 4.4 Punts de control

Un **punt de control** (*checkpoint*) guarda el model en un fitxer per a poder-lo tornar a carregar sense entrenar-lo de nou. `train.py` el guarda **només quan la pèrdua de validació millora**:

```python
def save_checkpoint(path, kind, model_args, model, tokenizer, step, val_loss) -> None:
    """Guarda tot el que cal per a tornar a carregar el model i generar text."""
    torch.save(
        {
            "kind": kind,                       # "gpt" o "bigram"
            "model_args": model_args,           # mides del model
            "state_dict": model.state_dict(),   # tots els pesos
            "chars": tokenizer.chars,           # el vocabulari
            "step": step,
            "val_loss": val_loss,
        },
        path,
    )
```

`model.state_dict()` és un diccionari amb tots els pesos del model: el nom de cada capa i el seu tensor. L'extensió `.pt` ve de PyTorch.

Per a carregar-lo, [generate.py](../codi/generate.py) reconstrueix el model amb les mateixes mides i hi posa els pesos:

- `map_location=device` carrega els tensors directament en el dispositiu indicat. Així un model entrenat en GPU es pot obrir en un portàtil sense GPU.
- `MODEL_CLASSES[checkpoint["kind"]]` tria la classe (`GPTLanguageModel` o `BigramLanguageModel`) a partir del text `"gpt"` o `"bigram"`.
- `**checkpoint["model_args"]` desempaqueta el diccionari de mides: `f(**{"n_embd": 128})` és el mateix que `f(n_embd=128)`.

```python
def load_model(path, device: str):
    """Reconstrueix el model i el tokenitzador a partir d'un punt de control."""
    checkpoint = torch.load(path, map_location=device)
    tokenizer = CharTokenizer("".join(checkpoint["chars"]))
    model = MODEL_CLASSES[checkpoint["kind"]](**checkpoint["model_args"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, tokenizer
```

!!! note "De Keras a PyTorch (IV)"
    `model.state_dict()` és l'equivalent de `model.get_weights()` de Keras: només els pesos, sense l'estructura. Per això guardem també les mides (`model_args`) i el vocabulari. Sense el vocabulari no sabríem quin caràcter correspon a cada número.

!!! warning "Els `.pt` no van a Git"
    Els punts de control (`gpt.pt`, `bigram.pt`) són fitxers binaris i, en models grans, ocupen molt. El fitxer `.gitignore` del repositori els exclou.

### 4.5 Hiperparàmetres: ràpid o millor

Els **hiperparàmetres** (*hyperparameters*) són els valors que decidim nosaltres abans d'entrenar; el model no els aprén. La configuració de classe està pensada perquè l'entrenament càpia en una sessió. Notació: `1e-3` vol dir $1 \cdot 10^{-3} = 0{,}001$ i `3e-4` vol dir $0{,}0003$; «0,83 M» vol dir 0,83 milions. Si tens temps (o GPU), pots canviar-los en [config.py](../codi/config.py):

| Hiperparàmetre | Classe | Per a millorar | Què canvia |
|---|---|---|---|
| `BLOCK_SIZE` | 64 | 128 – 256 | Context més llarg: frases més coherents. El cost de l'atenció creix amb el quadrat. |
| `N_EMBD` | 128 | 192 – 384 | Vectors més grans: més capacitat. |
| `N_LAYER` / `N_HEAD` | 4 / 4 | 6 / 6 | Més blocs i més caps. `N_EMBD` ha de ser divisible per `N_HEAD`. |
| `BATCH_SIZE` | 32 | 64 | Gradients més estables, però passos més lents. |
| `DROPOUT` | 0,1 | 0,2 | Més protecció contra el sobreajust en models grans. |
| `LEARNING_RATE` | 1e-3 | 3e-4 | Amb models grans convé una taxa d'aprenentatge més baixa. |
| `MAX_ITERS` | 3000 | 10.000 o més | Més passos. |

Mesures reals en el mateix portàtil (CPU), amb el mateix model de 0,83 M de paràmetres:

| Context | Lot | Temps per pas | 3000 passos | Validació final |
|---|---|---|---|---|
| 64 | 32 | 154 ms | 7,7 min | 1,510 |
| 128 | 32 | 351 ms | 17,6 min | 1,417 |
| 128 | 64 | 706 ms (estimació*) | ≈ 35 min | — |

\* Mesurat amb un script de prova durant 2 minuts, no amb un entrenament complet.

Doblar el context fa cada pas més del doble de lent, i millora la validació d'1,51 a 1,42. Si dobles també el lot, cada pas és quasi **5 vegades** més lent. Fes els canvis d'un en un i compara la pèrdua de validació final. Amb GPU, els temps baixen molt.

### 4.6 Temperatura

**Intuïció.** La temperatura (*temperature*) controla com d'**arriscat** és el mostreig:

- **Temperatura baixa (< 1):** el model tria quasi sempre els caràcters més probables. El text és més correcte, però repetitiu.
- **Temperatura alta (> 1):** les opcions improbables guanyen pes. El text és més variat, però amb més errors.

**Exemple numèric.** Amb els *logits* `[2,0; 1,0; 0,1]` i temperatura 0,5, pas a pas:

1. Dividim per la temperatura: $[2{,}0;\ 1{,}0;\ 0{,}1] / 0{,}5 = [4;\ 2;\ 0{,}2]$. Les diferències entre els números es fan **el doble** de grans.
2. Calculem l'exponencial ($e \approx 2{,}718$ elevat a cada número): $e^4 = 54{,}598$, $e^2 = 7{,}389$, $e^{0{,}2} = 1{,}221$.
3. Sumem: $54{,}598 + 7{,}389 + 1{,}221 = 63{,}209$.
4. Dividim cada un per la suma: $[0{,}8638;\ 0{,}1169;\ 0{,}0193]$.

Amb temperatura 1 (la *softmax* normal) eren $[0{,}66;\ 0{,}24;\ 0{,}10]$: ara el primer s'emporta molt més pes. Ho comprovem amb el codi per a tres temperatures:

```python
torch.set_printoptions(precision=2)
logits = torch.tensor([2.0, 1.0, 0.1])
for temperature in [0.5, 1.0, 2.0]:
    print(temperature, torch.softmax(logits / temperature, dim=0))
```

```text
0.5 tensor([0.86, 0.12, 0.02])
1.0 tensor([0.66, 0.24, 0.10])
2.0 tensor([0.50, 0.30, 0.19])
```

**Fórmula.** Dividim els *logits* per la temperatura $\tau$ (lletra grega *tau*) abans de la *softmax*. $z_i$ és el *logit* de l'opció $i$, i $\sum_j$ vol dir «suma per a totes les opcions $j$»:

$$
p_i = \frac{e^{z_i / \tau}}{\sum_j e^{z_j / \tau}}
$$

Amb $\tau = 1$ no canvia res. Amb $\tau \to 0$ (la temperatura s'acosta a 0), tota la probabilitat va al més probable. Amb $\tau$ molt gran, totes les opcions s'igualen.

**Mostres reals** (amb la llavor per defecte, 1337). La **llavor** (*seed*) és el número que fixa els números aleatoris: amb la mateixa llavor, el mateix model dona el mateix text. El *prompt* és el text inicial que li donem perquè el continue:

```bash
python generate.py --prompt "La barraca" --tokens 200 --temperature 0.5
```

```text
La barraca de las horas, con la coledad de la inferiz de la calle los de los luz que las obrillando en su hijo con el mar.
La madre los hermos contraba con la abuela amigación su consución de fuerza a la casa s
```

```bash
python generate.py --prompt "La barraca" --tokens 200 --temperature 1.0
```

```text
La barraca de besto; al ruco de los que llegaba. Se temido concemblo me prepel aguyosamente del nuego que se reconder manoso. ¿Eran los invisibles, ¡muchachas amarinas; por compañeros por faltas de todas las to
```

```bash
python generate.py --prompt "La barraca" --tokens 200 --temperature 1.5
```

```text
La barraca del esco; alerase á los oíra quedadi. Un tómic. Sence manmujeríolel aguyotado.
Vuñera como que su risota, en llana espresión:—Pubspaco, mamó faustri: éminamente de La extobrena, prefxitinta á la casa
```

- **A 0,5** hi ha més paraules reals i estructures típiques («de la calle», «con el mar», «La madre», «la abuela», «a la casa»), però repetitives.
- **A 1,5** apareixen paraules impossibles («manmujeríolel», «Pubspaco»).

### 4.7 *Top-k*

**Intuïció.** Encara que un caràcter tinga probabilitat molt baixa, de tant en tant eixirà, i un sol caràcter estrany pot espatllar una paraula. El ***top-k*** només deixa triar entre els $k$ caràcters més probables i descarta la resta.

**Exemple numèric.** Amb 4 *logits* i $k = 2$:

```python
logits = torch.tensor([2.0, 1.0, 0.1, -1.0])
top_values, _ = torch.topk(logits, 2)
logits[logits < top_values[-1]] = float("-inf")
print(logits, torch.softmax(logits, dim=0))
```

```text
tensor([2., 1., -inf, -inf]) tensor([0.73, 0.27, 0.00, 0.00])
```

Els dos descartats tenen ara probabilitat 0, perquè $e^{-\infty} = 0$. La probabilitat es reparteix entre els dos que queden: $e^2 = 7{,}389$ i $e^1 = 2{,}718$ sumen $10{,}107$, i $7{,}389 / 10{,}107 = 0{,}73$ i $2{,}718 / 10{,}107 = 0{,}27$.

**Fórmula.** Si $S_k$ és el conjunt (la col·lecció) de les $k$ opcions amb *logits* més grans, i $i \in S_k$ vol dir «l'opció $i$ és dins de $S_k$»:

$$
p_i = \begin{cases} \dfrac{e^{z_i}}{\sum_{j \in S_k} e^{z_j}} & \text{si } i \in S_k \\[2mm] 0 & \text{altrament} \end{cases}
$$

```bash
python generate.py --prompt "La barraca" --tokens 150 --top-k 5
```

```text
La barraca de servoraria de las belogracilles, que en ella, cariña cama de la cabeza desconocedida por sono desconocierdo.
Lo menor los hermos dos, seguían al a
```

La temperatura i el *top-k* es poden combinar. Prova, per exemple, `--temperature 0.8 --top-k 20`.

Així queda la funció `generate` completa de [model.py](../codi/model.py). Les lletres de forma són les de sempre: B = fragments del lot, T = posicions, V = mida del vocabulari i k = quantes opcions deixa el *top-k*. `top_values[:, [-1]]` és el $k$-èsim valor més gran de cada fila (el més xicotet dels que es queden): tot el que està per davall passa a $-\infty$:

```python
@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    was_training = model.training
    model.eval()  # sense dropout mentre generem
    for _ in range(max_new_tokens):
        # El GPT només admet block_size tokens: ens quedem amb els últims
        idx_cond = idx if model.block_size is None else idx[:, -model.block_size:]
        logits, _ = model(idx_cond)                                         # (B, T, V)
        logits = logits[:, -1, :] / temperature                             # (B, V)
        if top_k is not None:
            top_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))  # (B, k)
            logits[logits < top_values[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)                                   # (B, V)
        idx_next = torch.multinomial(probs, num_samples=1)                  # (B, 1)
        idx = torch.cat((idx, idx_next), dim=1)                             # (B, T+1)
    model.train(was_training)
    return idx
```

### 4.8 Límits del model

- **No entén el que escriu.** Només ha après quins caràcters solen anar darrere d'altres. Per això inventa paraules i les frases no tenen sentit.
- **Memòria curta.** Només veu els últims 64 caràcters, menys d'una línia. No pot mantindre un personatge ni un tema.
- **No sap fets.** No pot contestar preguntes, ni sobre les novel·les ni sobre res: no ha estat entrenat per a això.
- **Mateixa idea, escala molt diferent.** Els models com ChatGPT (GPT: *Generative Pre-trained Transformer*, Transformer generatiu preentrenat) fan servir la mateixa arquitectura, però amb milers de vegades més paràmetres i text, tokens de trossos de paraula i un entrenament addicional per a seguir instruccions.

### 4.9 Biaixos

Un model aprén **tot** el que hi ha en el corpus, també el que no voldríem:

- **Una sola veu.** Un sol autor i un sol estil. El model no sabrà escriure com un text d'avui.
- **Una sola època.** Les novel·les són de 1894 a 1902. L'ortografia és antiga («á» com a preposició, «Desperezóse») i el model la copia.
- **Les idees de l'època.** Les novel·les reflecteixen com veia la societat d'aquell temps els papers d'homes i dones, les classes socials o la religió, i el model pot reproduir-ho. Un model gran entrenat amb textos d'Internet reprodueix, de la mateixa manera, els biaixos d'Internet.

Triar el corpus és una decisió amb conseqüències: **el model és el seu corpus**.

### 4.10 Llicències

- **El corpus** és de domini públic: l'autor va morir el 1928. Ho expliquem en [dades/README.md](../dades/README.md).
- **El codi** segueix l'estructura de la classe d'Andrej Karpathy, amb llicència MIT (una llicència oberta creada en el MIT, l'Institut Tecnològic de Massachusetts): permet usar, copiar i modificar el codi si es manté l'avís d'autoria. La citem al final.
- **Si fas servir el teu propi corpus,** comprova que el pots usar: domini públic, una llicència oberta com Creative Commons (per exemple, CC BY-SA: cal citar l'autor, BY, i compartir les obres derivades amb la mateixa llicència, SA de *share alike*), o textos teus. Que un text siga en Internet **no** vol dir que el pugues fer servir per a entrenar.
- **Ús responsable.** El text generat pot semblar escrit per l'autor. No el presentes com si fora seu.

### 4.11 Consum

Entrenar el nostre model ha costat **7,7 minuts** d'un portàtil. Una estimació aproximada:

- El **watt** (W) mesura la **potència**, l'energia que gasta un aparell per segon. Un portàtil així gasta unes desenes de watts mentre treballa a ple rendiment.
- El **watt-hora** (Wh) mesura l'**energia** total: un aparell de 10 W encés durant una hora gasta 10 Wh.

Per tant, l'entrenament ha consumit **uns pocs watts-hora**, com tindre una bombeta LED encesa una estona.

Els models grans s'entrenen durant setmanes en milers de GPU, i el consum és d'un altre ordre de magnitud. A més, cada pregunta que se'ls fa també gasta energia. Per això cal pensar si cada ús de la IA val el que costa.

## Errors freqüents

- **Mirar només la pèrdua d'entrenament.** Pot baixar fins a quasi 0 mentre el model empitjora (secció 4.3).
- **Quedar-se amb el model de l'últim pas.** El millor és el de menor pèrdua de validació.
- **Canviar molts hiperparàmetres alhora.** No sabràs quin ha ajudat. Canvia'n un cada vegada.
- **Carregar un punt de control amb una configuració diferent.** `load_state_dict` falla si les mides no coincideixen. Per això el punt de control les guarda.
- **Temperatura 0.** Dividir per 0 dona l'error `RuntimeError: probability tensor contains either inf, nan or element < 0`. Per a triar sempre el més probable, usa `--top-k 1`: amb qualsevol llavor dona el mateix text («--¡Ah, que estaba en el camino…»).
- **Comparar mostres sense fixar la llavor.** Cada execució dona un text diferent. Usa `--seed` per a comparar en igualtat de condicions.

## Resum

- La pèrdua de validació és la que importa. Amb el corpus sencer, el GPT arriba a 1,51 en 7,7 minuts de CPU, i el bigrama es queda en 2,50.
- Hi ha sobreajust quan la validació puja mentre l'entrenament baixa. Es combat amb més dades, *dropout*, models més xicotets i guardant el millor punt de control.
- Un punt de control guarda els pesos, les mides i el vocabulari.
- Augmentar el context, la dimensió o el lot millora el model, però el temps creix ràpidament.
- La temperatura escala els *logits*: baixa vol dir previsible, alta vol dir variat. El *top-k* descarta les opcions poc probables.
- El model imita el corpus, amb els seus límits i biaixos. Les dades i el consum tenen conseqüències.

## Autoavaluació

1. En un entrenament, la pèrdua d'entrenament és 0,3 i la de validació 3,7. Què passa? Què faries?
2. Per què `train.py` guarda el punt de control només quan millora la validació?
3. Quines probabilitats donen els *logits* `[2,0; 1,0; 0,1]` amb temperatura 0,5? I amb *top-k* = 1?
4. Vols frases més coherents i tens una hora. Quin hiperparàmetre canviaries primer i per què?
5. Dona dos exemples de biaixos que el nostre model pot haver après del corpus.
6. Pots entrenar el model amb les cançons del teu grup preferit? Què hauries de comprovar?

??? success "Solucions"
    1. Sobreajust: el model ha memoritzat les dades d'entrenament. Calen més dades o més *dropout*, o un model més xicotet. També cal quedar-se amb el punt de control de menor validació.
    2. Perquè el model de l'últim pas pot estar sobreajustat. El de menor pèrdua de validació és el que millor generalitza.
    3. Amb 0,5: $[0{,}86;\ 0{,}12;\ 0{,}02]$. Amb *top-k* = 1: $[1;\ 0;\ 0]$, és a dir, sempre el primer.
    4. `BLOCK_SIZE` (per exemple, 128), perquè així el model veu més context. A canvi, cada pas tarda més del doble: compensa-ho amb un temps d'entrenament adequat.
    5. L'ortografia antiga («á» com a preposició) i les idees de 1900 sobre els papers d'homes i dones o les classes socials.
    6. Només si en tens permís: les lletres de cançons solen tindre drets d'autor. Cal comprovar-ne la llicència o demanar permís.

## Crèdits

Aquesta unitat segueix l'enfocament d'Andrej Karpathy en la classe [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY), de la sèrie [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html). El seu codi és en [karpathy/ng-video-lecture](https://github.com/karpathy/ng-video-lecture) i [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT), amb llicència MIT.
