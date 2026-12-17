# 0. Les peces d'un model Transformer

## Objectius

En acabar aquest apunt sabràs:

- Explicar, sense fórmules, com un model de llenguatge com ChatGPT converteix un text en una predicció.
- Reconéixer les peces d'un Transformer: tokenitzador, *embeddings*, atenció, bloc Transformer, capçal de sortida.
- Distingir codificador (*encoder*), descodificador (*decoder*) i les famílies de models que en resulten.
- Saber què separa el model que construirem en aquesta unitat d'un model gran, i què et caldria per a entrenar-ne un.

Aquest apunt és un **mapa**. No té codi: cada peça la programarem en els apunts següents, i a cada secció t'indiquem on.

## Idea clau

Tots els models de llenguatge actuals, des del nostre fins als models comercials, es construeixen amb **les mateixes peces**:

1. Un **tokenitzador** talla el text en trossos i els converteix en números.
2. Una taula d'***embeddings*** converteix cada número en un vector.
3. Una pila de **blocs Transformer** fa que cada posició del text reculla informació de les altres i la processe.
4. Un **capçal de sortida** dona la probabilitat de cada token possible com a continuació.

La gran diferència entre el nostre model i un model comercial no és el tipus de peces, sinó **l'escala**: quantes dades, quants paràmetres i quanta capacitat de càlcul.

## Explicació

### 0.1 Què fa un model de llenguatge

Un **model de llenguatge** (*language model*) fa una sola cosa: donat un text, calcula la **probabilitat de cada possible continuació**. Si li donem `La barraca estaba en la hu`, hauria de dir que `e` és molt probable (`huerta`) i que `z` és molt improbable.

Per a **generar** text repetim aquesta predicció en bucle:

1. El model calcula les probabilitats del token següent.
2. En triem un a l'atzar, segons aquestes probabilitats.
3. L'afegim al final del text i tornem al pas 1.

Fins i tot els xats més avançats generen les respostes així, token a token. No hi ha cap altre mecanisme amagat.

### 0.2 El mapa complet

```mermaid
flowchart TB
    A["Text: 'La barraca'"] --> B["1. Tokenitzador<br/>[33, 47, 1, 48, ...]"]
    B --> C["2. Embeddings de token<br/>+ embeddings de posició"]
    C --> D["3. Bloc Transformer 1<br/>atenció + MLP"]
    D --> E["Bloc Transformer 2"]
    E --> F["... N blocs"]
    F --> G["4. Capçal de sortida<br/>logits → softmax"]
    G --> H["Probabilitat de cada token<br/>' ' 71 %, ',' 19 %, '.' 5 %..."]
    H --> I["Triar un token<br/>(mostreig)"]
    I -->|"s'afig al text i es repeteix"| B
```

Les probabilitats del diagrama són reals: són les que dona el nostre model, ja entrenat, després de `La barraca` (apunt 3, secció 3.11). Ara veurem cada peça per separat.

### 0.3 El tokenitzador (*tokenizer*)

**Intuïció.** Una xarxa neuronal només treballa amb números. El **tokenitzador** talla el text en trossos, els **tokens** (*tokens*), i dona a cada tros un número, el seu **identificador** (*id*). La llista de tots els tokens possibles és el **vocabulari** (*vocabulary*).

Hi ha tres maneres de tallar. Amb la frase `La barraca estaba en la huerta.` (resultats reals amb el nostre corpus):

| Tokenització | Tokens | Quants |
|---|---|---|
| Per **caràcters** | `L` `a` ` ` `b` `a` `r` `r` `a` `c` `a` ` ` `e` `s` `t` `a` … | 31 |
| Per **paraules** | `La` `barraca` `estaba` `en` `la` `huerta` `.` | 7 |
| Per **subparaules** (BPE) | `la` `bar` `ra` `ca` `estaba` `en` `la` `h` `uer` `ta` `.` | 11 |

- **Per caràcters** (el que farem nosaltres): el vocabulari és molt xicotet (98 caràcters en el nostre corpus) i qualsevol paraula es pot escriure. A canvi, els textos són molt llargs en tokens, i el model ha d'aprendre a lletrejar.
- **Per paraules:** els textos són curts, però el vocabulari és enorme (en el nostre corpus, 53.137 paraules diferents) i una paraula que no ha vist mai no es pot representar.
- **Per subparaules:** el punt mitjà, i el que fan servir els models grans. L'algorisme més conegut és el **BPE** (*Byte Pair Encoding*, codificació per parells de bytes). Comença amb caràcters i **fusiona repetidament el parell de tokens que apareix més vegades** en el corpus. Les paraules freqüents acaben sent un sol token (`estaba`) i les rares es trossegen (`h` `uer` `ta`).

Hem provat un BPE de joguet sobre el nostre corpus, en minúscules i amb 300 fusions. Les primeres fusions que aprén són `de`, `la`, `en`, `os`, `ra`, `es`…: els parells més freqüents del castellà. I una paraula que no és en el corpus es pot escriure igualment amb trossos: `barraquetes` → `bar` `ra` `que` `tes`.

GPT-2, un model d'OpenAI de 2019, fa servir un BPE amb un vocabulari de 50.257 tokens.

**On ho programem:** apunt 1, secció 1.5 (tokenitzador per caràcters).

### 0.4 Els *embeddings*: de números a vectors

**Intuïció.** Un identificador com el 47 (la `a`) no diu res del token: és només una posició en una llista. Per això cada identificador es converteix en un **vector**, una llista de números (128 en el nostre model). Aquesta conversió és l'***embedding*** (*embedding*, «incrustació»): una taula amb una fila per token del vocabulari.

Els números de la taula **no els posem nosaltres**: comencen a l'atzar i el model els aprén durant l'entrenament. Al final, els tokens que es comporten de manera semblant acaben amb vectors semblants. En el nostre model ja entrenat, els vectors més pròxims (resultats reals) són:

| Token | Els seus veïns més pròxims |
|---|---|
| `a` | `A`, `Ó`, `8`, `á` |
| `e` | `E`, `ô`, `è`, `É` |
| `.` | `?`, `!`, `:`, `X` |

Ningú li ha dit al model que `a` i `á` són la mateixa lletra, ni que `.`, `?` i `!` tanquen frases: ho ha deduït perquè apareixen en llocs semblants del text. També hi ha veïns sense sentit (`8`, `X`): són caràcters tan rars que el model quasi no n'ha après res.

**L'*embedding* de posició.** Amb els tokens sols, el model no sabria **en quin ordre** van: `el gos mossega l'home` i `l'home mossega el gos` tindrien els mateixos vectors. Per això se suma a cada token un segon vector que depén de la seua **posició** (1a, 2a, 3a…), d'una altra taula que també s'aprén.

**On ho programem:** apunt 2, secció 2.2 (*embedding* de token) i apunt 3, secció 3.8 (*embedding* de posició).

### 0.5 L'atenció: les paraules es miren entre elles

**Intuïció.** Per a entendre una paraula cal mirar-ne el context. En la frase:

> El xiquet va deixar la bicicleta al pati perquè **estava** cansat.

Qui està cansat? Per a predir bé la paraula següent a `estava`, el model ha de mirar enrere i descobrir que el subjecte és `el xiquet`, no `la bicicleta` ni `el pati`. L'**atenció** (*attention*) és el mecanisme que ho permet: cada posició del text **mira les altres posicions i decideix a quines fa més cas**.

Com funciona, en tres idees:

- Cada posició fa una **pregunta**, la **consulta** (*query*): «busque el subjecte de la frase».
- Cada posició mostra una **etiqueta**, la **clau** (*key*): «sóc un nom masculí singular».
- Quan una consulta i una clau encaixen, la posició que pregunta s'emporta molta informació de l'altra, el seu **valor** (*value*). Si no encaixen, se n'emporta poca.

El resultat és que cada posició acaba amb un vector que **resumeix el context que li interessa**. Les consultes, les claus i els valors no els programem nosaltres: el model aprén a calcular-los.

**Diversos caps.** Un sol mecanisme d'atenció només pot buscar una cosa alhora. Per això se'n posen diversos en paral·lel, els **caps** (*heads*): un pot buscar la lletra anterior, un altre el principi de la paraula, un altre el subjecte… És l'**atenció multicap** (*multi-head attention*).

**On ho programem:** apunt 3, seccions 3.2 a 3.5.

### 0.6 El bloc Transformer

Un **bloc Transformer** (*Transformer block*) combina dues parts:

1. **Comunicar-se:** l'atenció multicap. Cada posició reculla informació de les altres.
2. **Pensar:** una xarxa densa xicoteta, la **MLP** (*multilayer perceptron*, perceptró multicapa), que processa cada posició per separat. És com dues capes `Dense` de Keras.

A més, té dues peces que fan que l'entrenament funcione amb molts blocs:

- **Connexions residuals** (*residual connections*): cada part **suma** el seu resultat al vector que ja hi havia, en compte de substituir-lo. Cada bloc fa una correcció xicoteta.
- **Normalització de capa** (*layer normalization*): manté els números del vector en una escala raonable perquè no creixen ni s'encongeixen d'un bloc a l'altre.

Un model és una **pila de blocs iguals**, l'un damunt de l'altre: el nostre en té 4, GPT-2 en té 12 i els models grans actuals, desenes. Els primers blocs capten relacions properes (lletres de la mateixa paraula) i els últims, relacions més llunyanes. En el nostre model ho hem pogut mesurar: els caps del primer bloc miren uns 3 caràcters enrere, i els de l'últim, uns 10 (apunt 3, secció 3.11).

**On ho programem:** apunt 3, seccions 3.5 a 3.7.

### 0.7 El capçal de sortida: de vectors a probabilitats

Després de l'últim bloc, cada posició té un vector que resumeix tot el que ha vist. El **capçal de sortida** (*output head*), una capa lineal, el converteix en una puntuació per a cada token del vocabulari: els ***logits*** (*logits*). Una funció anomenada ***softmax*** converteix aquestes puntuacions en **probabilitats**: números entre 0 i 1 que sumen 1.

Per a generar, triem el token següent a l'atzar segons aquestes probabilitats. Dos controls canvien com es tria:

- La **temperatura** (*temperature*): baixa, el model tria quasi sempre el més probable; alta, s'arrisca més.
- El ***top-k***: només es pot triar entre els $k$ tokens més probables.

**On ho programem:** apunt 2, secció 2.3 (*logits* i *softmax*) i apunt 4, seccions 4.6 i 4.7 (temperatura i *top-k*).

### 0.8 Codificador i descodificador

El Transformer es va presentar el 2017 en l'article [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) per a **traduir** textos. Tenia dues meitats:

- El **codificador** (*encoder*) llig la frase original sencera. Cada paraula pot mirar **totes** les altres, les d'abans i les de després, perquè la frase original ja està completa.
- El **descodificador** (*decoder*) escriu la traducció paraula a paraula. Cada paraula només pot mirar les **anteriors**, perquè les següents encara no s'han escrit. Això s'aconsegueix amb la **màscara causal** (*causal mask*), que tapa el futur. A més, el descodificador mira el resultat del codificador amb una atenció especial, l'**atenció creuada** (*cross-attention*): així sap què ha de traduir.

```mermaid
flowchart LR
    A["Frase original<br/>'La barraca'"] --> B["Codificador<br/>mira en totes direccions"]
    B -->|"atenció creuada"| C["Descodificador<br/>només mira enrere"]
    D["Traducció fins ara<br/>'The'"] --> C
    C --> E["Paraula següent<br/>'hut'"]
```

D'aquesta idea n'han eixit tres famílies de models:

| Família | Mira el futur? | Per a què serveix | Exemple |
|---|---|---|---|
| Només **codificador** | Sí, en totes direccions | **Entendre** text: classificar, detectar sentiments, buscar documents semblants | [BERT](https://arxiv.org/abs/1810.04805) (2018) |
| Només **descodificador** | No (màscara causal) | **Generar** text | GPT-2, ChatGPT i **el nostre model** |
| **Codificador i descodificador** | El codificador sí; el descodificador no | **Transformar** un text en un altre: traduir, resumir | El Transformer original, [T5](https://arxiv.org/abs/1910.10683) (2019) |

El nostre model és **només descodificador** (*decoder-only*): no té codificador ni atenció creuada, perquè no ha de traduir res, només continuar el text. És la mateixa família que els grans models conversacionals.

**On ho programem:** la màscara causal, en l'apunt 3, secció 3.3.

### 0.9 Com s'entrena un model

**Preentrenament** (*pre-training*). Es dona al model un corpus enorme de text i se l'entrena a **predir el token següent** en cada posició. No cal que ningú etiquete res: el mateix text conté les respostes. És el que farem nosaltres, amb un corpus de 2,5 milions de caràcters.

Durant l'entrenament, el model mesura com s'equivoca amb una **funció de pèrdua** (*loss*), l'entropia creuada, i corregeix tots els seus números una mica cada vegada amb el **descens de gradient** (*gradient descent*). Tot això ho veurem en l'apunt 2.

El preentrenament dona un model que **continua textos**, però que no sap conversar. Els assistents com ChatGPT passen per més fases:

- **Ajust fi** (*fine-tuning*): s'entrena una mica més amb exemples d'una tasca concreta, per exemple preguntes amb les seues respostes, perquè aprenga a seguir instruccions.
- **Aprenentatge amb preferències humanes:** persones valoren quines respostes són millors i el model s'ajusta per a donar respostes com les preferides. La tècnica més coneguda és l'RLHF (*Reinforcement Learning from Human Feedback*, aprenentatge per reforç a partir de valoracions humanes).

Nosaltres només farem el preentrenament. Per això el nostre model imitarà l'estil del corpus, però no contestarà preguntes.

### 0.10 Del nostre model a un model gran

La taula compara el nostre model amb GPT-2 en la seua versió més xicoteta, el model que Andrej Karpathy reprodueix amb [nanoGPT](https://github.com/karpathy/nanoGPT), el projecte en què es basa aquesta unitat:

| | El nostre model | GPT-2 xicotet (2019) |
|---|---|---|
| Tipus | Només descodificador | Només descodificador |
| Tokenitzador | Caràcters (98 tokens) | BPE (50.257 tokens) |
| Blocs | 4 | 12 |
| Caps d'atenció per bloc | 4 | 12 |
| Mida de cada vector | 128 | 768 |
| Context (tokens que veu alhora) | 64 | 1.024 |
| Paràmetres | 0,83 milions | 124 milions |
| Corpus | 2,5 milions de caràcters (7 novel·les) | WebText: 40 GB de text de pàgines web |
| Maquinari i temps | Un portàtil sense GPU, 7,7 minuts | Amb nanoGPT: 8 GPU A100, uns 4 dies |

Fonts: la [fitxa del model GPT-2](https://huggingface.co/openai-community/gpt2) (paràmetres, vocabulari, context i corpus), el codi de [nanoGPT](https://github.com/karpathy/nanoGPT/blob/master/model.py) (blocs, caps i mida dels vectors) i el seu README (maquinari i temps).

**El que és igual és el codi.** Si en el nostre `config.py` posem les mides de GPT-2 (vocabulari 50.257, context 1.024, vectors de 768, 12 caps i 12 blocs), el nostre propi codi crea un model de 163 milions de paràmetres. Hem fet la prova. La diferència amb els 124 milions de GPT-2 ve d'un sol detall: GPT-2 fa servir la mateixa taula per a l'*embedding* de token i per al capçal de sortida, i nosaltres en tenim dues. Sense la del capçal ($768 \times 50.257 + 50.257 = 38{,}6$ milions), ens quedem en 124,4 milions: quasi exactament GPT-2.

**El que canvia és l'escala.** Per a passar del nostre model a un com GPT-2, et caldria:

1. **Un corpus gran:** milers de vegades més text. El de GPT-2 (40 GB) és unes 15.000 vegades més gran que el nostre (2,6 MB).
2. **Un tokenitzador de subparaules** (BPE), en compte de caràcters.
3. **Hiperparàmetres més grans:** canviar uns pocs números en `config.py`.
4. **Capacitat de càlcul:** GPU potents i temps. Amb menys GPU, o menys potents, l'entrenament tarda molt més; en CPU, no és viable.

Els models comercials actuals segueixen la mateixa recepta amb més escala encara, més dades i les fases d'ajust de la secció 0.9. Les peces bàsiques són les que construirem en aquesta unitat.

### 0.11 Glossari

| Terme | En anglés | Què és | On el programem |
|---|---|---|---|
| Token | *token* | Tros de text (un caràcter, una paraula o una subparaula) | Apunt 1 |
| Vocabulari | *vocabulary* | Llista de tots els tokens possibles | Apunt 1 |
| Tokenitzador | *tokenizer* | Converteix text en tokens i tokens en text | Apunt 1 |
| *Embedding* | *embedding* | Taula que converteix cada token (o posició) en un vector que s'aprén | Apunts 2 i 3 |
| Paràmetre | *parameter* | Cada número del model que s'ajusta durant l'entrenament | Apunt 2 |
| *Logits* | *logits* | Puntuació de cada token abans de convertir-la en probabilitat | Apunt 2 |
| *Softmax* | *softmax* | Converteix puntuacions en probabilitats que sumen 1 | Apunt 2 |
| Pèrdua | *loss* | Número que mesura com s'equivoca el model | Apunt 2 |
| Atenció | *attention* | Mecanisme pel qual cada posició reculla informació de les altres | Apunt 3 |
| Consulta, clau, valor | *query*, *key*, *value* | Els tres vectors amb què es calcula l'atenció | Apunt 3 |
| Cap d'atenció | *attention head* | Un mecanisme d'atenció; se'n posen diversos en paral·lel | Apunt 3 |
| Màscara causal | *causal mask* | Impedeix que una posició mire les posicions futures | Apunt 3 |
| Bloc Transformer | *Transformer block* | Atenció + MLP, amb connexions residuals i normalització | Apunt 3 |
| Codificador | *encoder* | Part que llig un text sencer mirant en totes direccions | (no el fem servir) |
| Descodificador | *decoder* | Part que genera text mirant només enrere | Apunt 3 |
| Context | *context*, *block size* | Quants tokens veu el model alhora | Apunts 1 i 3 |
| Preentrenament | *pre-training* | Entrenar a predir el token següent amb molt de text | Apunts 2 a 4 |
| Ajust fi | *fine-tuning* | Entrenament addicional per a una tasca concreta | (no el fem) |
| Temperatura | *temperature* | Controla com d'arriscada és la tria del token següent | Apunt 4 |

## Errors freqüents

- **«ChatGPT entén el que diu.»** Un model de llenguatge calcula probabilitats del token següent a partir dels patrons del text amb què s'ha entrenat. Que el resultat semble raonat no vol dir que el model tinga una comprensió com la humana.
- **«Un Transformer sempre té codificador i descodificador.»** El Transformer original sí, però GPT i el nostre model només tenen descodificador, i BERT només codificador.
- **«Els models grans funcionen amb una tecnologia diferent.»** Les peces són les mateixes: tokenitzador, *embeddings*, blocs d'atenció i MLP, capçal de sortida. Canvien l'escala, les dades i les fases d'entrenament posteriors.
- **«Més paràmetres sempre és millor.»** Un model gran amb poques dades memoritza el corpus en compte d'aprendre'n les regularitats (és el **sobreajust**, apunt 4). Les dades i els paràmetres han de créixer junts.
- **«El model guarda el text i el copia.»** El model guarda números (els paràmetres), no el text. Ara bé, si es sobreentrena o un fragment es repeteix molt en el corpus, pot arribar a reproduir-lo quasi literalment.

## Resum

- Un model de llenguatge prediu el token següent. Per a generar, repeteix la predicció en bucle.
- Les peces són: tokenitzador → *embeddings* de token i de posició → pila de blocs Transformer (atenció + MLP) → capçal de sortida → probabilitats.
- L'atenció permet que cada posició reculla informació de les altres amb consultes, claus i valors.
- El codificador mira en totes direccions (entendre); el descodificador només mira enrere (generar). GPT i el nostre model són només descodificador.
- Els assistents conversacionals afegeixen, després del preentrenament, un ajust fi i un aprenentatge amb preferències humanes.
- El nostre codi, amb les mides de GPT-2, crea un model de la mateixa mida. El que el separa d'un model gran són les dades, el tokenitzador i la capacitat de càlcul.

## Autoavaluació

1. Escriu, en ordre, les quatre peces per on passa un text dins d'un model com GPT.
2. Per què els models grans no tokenitzen per caràcters ni per paraules senceres?
3. Sense *embeddings* de posició, què no podria distingir el model?
4. En la frase «La xiqueta va agafar el llibre perquè **ella** el volia llegir», a quina paraula hauria de fer més cas l'atenció des d'`ella`?
5. Per a classificar opinions de clients en positives o negatives, triaries un model només codificador o només descodificador? Per què?
6. Què et faltaria per a entrenar un model de la mida de GPT-2 amb el codi d'aquesta unitat?

??? success "Solucions"
    1. Tokenitzador, *embeddings* (de token i de posició), blocs Transformer i capçal de sortida.
    2. Per caràcters, els textos tindrien massa tokens i el model hauria d'aprendre a lletrejar. Per paraules, el vocabulari seria enorme i les paraules noves no es podrien representar. Les subparaules (BPE) són el punt mitjà.
    3. L'ordre de les paraules: «el gos mossega l'home» i «l'home mossega el gos» serien iguals per al model.
    4. A `xiqueta`: és el subjecte a què es refereix `ella`.
    5. Només codificador (com BERT): per a classificar convé llegir el text sencer en totes direccions, i no cal generar text.
    6. Un corpus molt més gran, un tokenitzador BPE, posar les mides de GPT-2 en `config.py` i GPU potents durant dies.
