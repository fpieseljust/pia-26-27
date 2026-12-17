# Pràctica 3. Entrenar el GPT

## Objectius

- Entrenar el GPT complet en el teu equip i interpretar-ne l'eixida.
- Aplicar a mà la màscara causal i comprovar que el futur no canvia les prediccions del passat.
- Comptar els paràmetres d'un Transformer a partir de les seues mides.
- Visualitzar a quines posicions fa cas l'atenció d'un model entrenat.

Abans de començar, llig l'[apunt 3](../apunts/03-atencio-i-transformer.md).

## Requisits

- Les pràctiques [1](p1-entorn-i-tokens.md) i [2](p2-bigrames.md) fetes.
- El *notebook* `codi/p3-gpt.ipynb`.
- Uns 8 minuts de CPU per a l'entrenament. Si el portàtil va amb bateria, connecta'l al corrent.

## Temps estimat

- Passos 1 a 7 (a classe): 35 minuts. L'entrenament funciona mentre fas els passos 2 a 5.
- Nivell mitjà i ampliació (fora de classe): 40 minuts.

## Passos

### Pas 1. Llançar l'entrenament (el primer de tot!)

En un terminal amb l'entorn activat:

```bash
cd codi
python train.py
```

No el tanques: deixa'l funcionant i passa al pas 2.

**Comprovació:** les primeres línies han de ser semblants a aquestes. La pèrdua inicial ha d'estar prop de $\ln 98 = 4{,}585$.

```text
Model: gpt | paràmetres: 825,186 | dispositiu: cpu
Vocabulari: 98 caràcters | pèrdua inicial esperada ln(V) = 4.5850
Tokens d'entrenament: 2,266,567 | de validació: 251,841
pas     0 | entrenament 4.6551 | validació 4.6544 |    3.3 s  (guardat)
pas   300 | entrenament 2.0499 | validació 2.0693 |   49.3 s  (guardat)
```

En un portàtil amb un processador AMD Ryzen 5 5625U i sense GPU (targeta gràfica), l'entrenament complet tarda **7,7 minuts**. En el teu equip el temps pot ser diferent.

### Pas 2. La màscara causal a mà

En el *notebook*, executa la cel·la d'identificació. Després completa el `# TODO:` del pas 2 amb `scores.masked_fill(tril == 0, float("-inf"))`.

**Comprovació:**

```text
tensor([[1.0000, 0.0000, 0.0000],
        [0.2497, 0.7503, 0.0000],
        [0.1543, 0.1543, 0.6914]])
Suma de cada fila: tensor([1., 1., 1.])
```

Damunt de la diagonal tot és 0, i cada fila suma 1.

### Pas 3. Un cap d'atenció

Executa la cel·la del pas 3.

**Comprovació:**

```text
Eixida: torch.Size([1, 8, 32]) | pesos d'atenció: torch.Size([1, 8, 8])
```

En el lliurament, explica d'on ix cada número de les dues formes. Recorda: `(B, T, H)` i `(B, T, T)`, amb B = fragments del lot, T = posicions i H = mida del cap.

### Pas 4. El futur no canvia el passat

La cel·la del pas 4 crea un GPT, canvia el token de la posició 10 i compara les prediccions.

**Comprovació:**

```text
posició 8: prediccions iguals = True
posició 9: prediccions iguals = True
posició 10: prediccions iguals = False
posició 11: prediccions iguals = False
posició 12: prediccions iguals = False
```

En el lliurament, explica per què les posicions 8 i 9 no canvien i les 10, 11 i 12 sí.

### Pas 5. Comptar paràmetres a mà

Completa els `# TODO:` del pas 5 amb el càlcul de cada peça, per a la configuració «per a millorar»: $V = 98$, context 128, dimensió 192, 6 caps i 6 blocs. Fes servir la taula de la secció 3.10 de l'apunt 3. En el codi de la cel·la, les lletres són:

- `V = 98`: mida del vocabulari (caràcters diferents).
- `T = 128`: context, el nombre màxim de posicions (`BLOCK_SIZE`).
- `C = 192`: quantitat de números del vector de cada posició (`N_EMBD`).
- `L = 6`: nombre de blocs (*layers*, capes; `N_LAYER`).

El nombre de caps no canvia el total: els 6 caps de 32 ocupen el mateix que un de 192.

**Comprovació:** el teu càlcul coincideix amb el de `count_parameters`:

```text
El meu càlcul: 2728418 | count_parameters: 2728418
```

### Pas 6. Resultat de l'entrenament i generació

Quan l'entrenament del pas 1 acabe, comprova'n el final:

```text
pas  3000 | entrenament 1.4326 | validació 1.5096 |  460.9 s  (guardat)

Temps total: 7.7 min (154 ms per pas)
Millor pèrdua de validació: 1.5096 -> gpt.pt
```

Després genera text:

```bash
python generate.py --prompt "La barraca" --tokens 300
```

**Comprovació:**

- La validació final està prop d'**1,5**: molt millor que el 2,50 del bigrama.
- El text té paraules reals, signes de diàleg i puntuació, encara que les frases no tinguen sentit.

### Pas 7. Mapa d'atenció

Executa la cel·la del pas 7. Carrega `gpt.pt` i dibuixa els pesos d'atenció del primer cap del primer bloc per a «La barraca».

**Comprovació:** el mapa és un triangle (damunt de la diagonal tot és blanc), i el color fosc es concentra prop de la diagonal, en els caràcters anteriors.

![Mapa de calor de 10 per 10 amb els pesos d'atenció del bloc 1, cap 1, per al text «La barraca». Damunt de la diagonal tot és blanc. Cada fila té el color més fosc en els dos caràcters anteriors.](../img/p3-mapa-atencio.png)

### Nivell mitjà. Tots els caps

La cel·la «Nivell mitjà» dibuixa els mapes de tots els caps de tots els blocs per a una frase més llarga. Completa el `# TODO:` per a calcular la distància mitjana a què mira cada cap (pista: apunt 3, secció 3.11).

**Comprovació:** amb el model entrenat de referència ix:

```text
bloc 1: [2.6, 3.3, 3.4, 1.8]
bloc 2: [4.9, 7.9, 5.0, 4.7]
bloc 3: [5.7, 6.1, 5.5, 5.7]
bloc 4: [8.0, 9.2, 7.5, 9.5]
```

En el lliurament, comenta quins caps miren a prop i quins més lluny, i com canvia d'un bloc a l'altre.

### Ampliació. Un model que fa trampa

La cel·la «Ampliació» entrena un GPT durant 300 passos (menys d'un minut) i en mostra la pèrdua i una mostra de text.

1. **Executa-la primer tal com està.** Entrena el model **correcte**, amb màscara. Amb la llavor fixada has d'obtindre:

    ```text
    300 passos en 46 s | entrenament 2.0615 | validació 2.0789
    ```

2. **Completa el `# TODO:` amb `head.tril.fill_(1)`**, per a desactivar la màscara, i torna-la a executar.

**Comprovació:** el model sense màscara dona:

```text
300 passos en 46 s | entrenament 0.0507 | validació 0.0513
La barracaa barabaabÁaabaaba baabaababbabaabaabbarababaabrarbababadobabademabdabibababrrebgrdbbb babbdibrbr bbbbíbnbbb bbbrbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbrbbbbbbbbbbbbbbb.bbbbbbbbbbbbbbbbbbbbbbbbbbbbb
```

En el lliurament, compara les dues execucions: la pèrdua i el text generat. Respon: per què la pèrdua és tan baixa? Per què el text és tan dolent?

## Comprovació

- [ ] Entrenament complet, amb una validació final prop d'1,5 i `gpt.pt` creat.
- [ ] Màscara causal aplicada: zeros damunt de la diagonal i files que sumen 1.
- [ ] Les posicions anteriors a la 10 no canvien en modificar el token 10.
- [ ] Recompte de paràmetres igual al de `count_parameters`.
- [ ] Text generat pel GPT i mapa d'atenció.

## Lliurament

Un PDF amb les captures següents, cadascuna amb un títol i 1–3 línies d'explicació. Data límit: **dijous 7 de gener de 2027**.

| Nivell | Captures |
|---|---|
| Bàsic | 1. Terminal amb l'entrenament complet: inici, final i temps total. Ha de veure's el teu usuari. |
| | 2. Cel·les dels passos 2, 3 i 4, amb l'explicació. |
| | 3. Cel·la del pas 5 amb el teu càlcul. |
| | 4. Text generat (pas 6) i mapa d'atenció (pas 7). |
| Mitjà | 5. Mapes de tots els caps, distàncies i comentari. |
| Ampliació | 6. Pèrdua i text del model sense màscara, amb la comparació i les respostes. |

## Criteris d'avaluació

Es fa servir la rúbrica comuna de la unitat ([PLA.md](../PLA.md), apartat «Avaluació»):

| Criteri | En aquesta pràctica |
|---|---|
| Comprovacions del nivell bàsic (4 p.) | Entrenament complet amb validació ≈ 1,5, màscara correcta, prova de causalitat, recompte de paràmetres correcte, text i mapa |
| Interpretació (3 p.) | Explica les formes del cap, per què el futur no canvia el passat i què mostra el mapa d'atenció |
| Experimentació (2 p.) | Mitjà: tots els caps i distàncies comentades (1 p.). Ampliació: model sense màscara comparat i explicat (2 p.) |
| Presentació (1 p.) | Captures llegibles, amb títol i amb la cel·la d'identificació |
