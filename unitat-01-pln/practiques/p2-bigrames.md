# Pràctica 2. El model de bigrames

## Objectius

- Comprovar que la pèrdua inicial d'un model que no sap res és $\ln V$ (el logaritme natural de $V$, la mida del vocabulari; apunt 2, secció 2.4).
- Fer servir el sobreajust d'un lot com a prova que el model aprén, i entendre'n el límit.
- Entrenar el bigrama, generar text i mirar què ha après.
- Estudiar l'efecte de la taxa d'aprenentatge i del nombre de passos.

Abans de començar, llig l'[apunt 2](../apunts/02-predir-el-token-seguent.md).

## Requisits

- La [pràctica 1](p1-entorn-i-tokens.md) feta: l'entorn funcionant i els tests en verd.
- El *notebook* `codi/p2-bigrames.ipynb`.

## Temps estimat

- Passos 1 a 5 (a classe): 35 minuts.
- Nivell mitjà i ampliació (fora de classe): 30 minuts.

## Passos

Executa primer les dues cel·les inicials del *notebook*: la d'identificació i la de preparació.

**Comprovació:**

```text
Vocabulari: 98 | entrenament: 2266567 | validació: 251841
```

### Pas 1. La pèrdua inicial

Executa la cel·la del pas 1. Crea un bigrama nou i en calcula la pèrdua amb un lot.

**Comprovació:**

```text
Forma dels logits: torch.Size([4, 8, 98])
Pèrdua inicial: 4.5891
ln(V): 4.585
```

La forma `[4, 8, 98]` és `(B, T, V)`: B = 4 fragments del lot, T = 8 posicions per fragment i V = 98 puntuacions, una per caràcter del vocabulari. `ln(V)` és $\ln 98$.

Les dues xifres s'han d'assemblar. En el lliurament, explica per què.

### Pas 2. Sobreajustar un sol lot

Executa la cel·la del pas 2. Entrena 300 passos sempre amb el mateix lot menut.

**Comprovació:**

```text
0 4.5891
100 0.8301
200 0.8193
300 0.8152
```

La pèrdua baixa molt de pressa, però s'estanca prop de 0,8. En el lliurament, explica per què el bigrama no pot arribar a 0 ni amb un sol lot. Pista: apunt 2, secció 2.10.

### Pas 3. Entrenar el bigrama

En un terminal amb l'entorn activat:

```bash
cd codi
python train.py --model bigram
```

**Comprovació:** l'entrenament tarda uns segons. La pèrdua de validació baixa de 4,59 a uns **2,50**. Les columnes són el pas, la pèrdua amb dades d'entrenament, la pèrdua amb dades de validació (que el model no veu mai per a aprendre) i els segons passats; `(guardat)` indica que s'ha guardat el model perquè la validació ha millorat:

```text
pas     0 | entrenament 4.5871 | validació 4.5871 |    0.1 s  (guardat)
...
pas  3000 | entrenament 2.4896 | validació 2.4968 |    5.0 s  (guardat)
```

S'han creat els fitxers `bigram.pt` (el model; `.pt` ve de PyTorch) i `losses-bigram.csv` (les pèrdues, en una taula de text CSV, *comma-separated values*, amb les columnes separades per comes). Els necessitaràs en la pràctica 4.

### Pas 4. Generar text

```bash
python generate.py --checkpoint bigram.pt --tokens 200
```

`--checkpoint` indica el fitxer del model i `--tokens`, quants caràcters cal generar.

**Comprovació:** ix un text amb espais, majúscules i síl·labes que recorden el castellà, però sense paraules reals. Per exemple:

```text
Qu udi..
Eu ha do crnfergopacimuxh?K«xcu Wò'UgornÁJ7Oysab5Íya ega y(ptuñó llosis ho eq dyecòuérad!îT
```

### Pas 5. Què ha après després de la `q`?

En el corpus, totes les `q` van seguides de `u`. Mirem si el model ho ha après. Completa el `# TODO:` de la cel·la del pas 5 per a convertir els *logits* en probabilitats amb `torch.softmax(row, dim=0)`.

**Comprovació:**

```text
'u' 0.602
'¡' 0.004
'ô' 0.004
'/' 0.004
'C' 0.004
```

La `u` és, amb diferència, la més probable. Però només té un 0,60, quan en el corpus és el 100 %. El model encara no ha acabat d'aprendre: recorda que en el pas 3 la pèrdua encara baixava. La resta de caràcters es repartixen el 40 % que queda, a parts quasi iguals. En el lliurament, explica per què.

### Nivell mitjà. Taxa d'aprenentatge i nombre de passos

La cel·la «Nivell mitjà» defineix `train_bigram(learning_rate, max_iters)`. Aquesta funció entrena un bigrama nou i en retorna la pèrdua de validació.

La **taxa d'aprenentatge** (*learning rate*, abreviada `lr`) és la mida de cada passa del descens de gradient (apunt 2, secció 2.6). `1e-3` vol dir $1 \cdot 10^{-3} = 0{,}001$; `1e-2` = 0,01 i `1e-1` = 0,1.

1. Completa el primer `# TODO:` per a provar les taxes `1e-3`, `1e-2` i `1e-1`, amb 3000 passos.
2. Completa el segon per a provar `1e-3` amb 10000 passos.

**Comprovació:** amb la llavor fixada, has d'obtindre aproximadament:

```text
lr = 0.001 | 3000 passos | validació = 2.4956
lr = 0.01 | 3000 passos | validació = 2.3187
lr = 0.1 | 3000 passos | validació = 2.3229
lr = 0.001 | 10000 passos | validació = 2.3250
```

En el lliurament, fes una taula amb els resultats i explica quina taxa trauries i per què.

### Ampliació. Un bigrama fet només amb comptes

Sense xarxa ni gradients: comptem quantes vegades va cada caràcter darrere d'un altre en el text d'entrenament, i convertim els comptes en probabilitats. Completa el `# TODO:` seguint la pista del comentari.

**Comprovació:**

```text
Pèrdua de validació del bigrama per comptes: 2.3147
```

En el lliurament, compara aquesta pèrdua amb la del bigrama entrenat amb gradients i amb la millor del nivell mitjà. Per què el bigrama per comptes és el millor bigrama possible? Pista: quan es fan servir comptes, les probabilitats són exactament les freqüències del text d'entrenament.

## Comprovació

- [ ] Pèrdua inicial ≈ 4,58, igual que $\ln 98$.
- [ ] Sobreajust d'un lot: la pèrdua baixa i s'estanca prop de 0,8, i saps explicar per què.
- [ ] `bigram.pt` i `losses-bigram.csv` creats, amb validació ≈ 2,50.
- [ ] Text generat pel bigrama.
- [ ] Probabilitats després de `q`.

## Lliurament

Un PDF amb les captures següents, cadascuna amb un títol i 1–3 línies d'explicació. Data límit: **dijous 7 de gener de 2027**.

| Nivell | Captures |
|---|---|
| Bàsic | 1. Cel·les d'identificació i del pas 1 (pèrdua inicial). |
| | 2. Cel·la del pas 2 (sobreajust d'un lot) amb l'explicació de per què s'estanca. |
| | 3. Terminal amb l'entrenament del bigrama (pas 3) i el text generat (pas 4). |
| | 4. Cel·la del pas 5 (probabilitats després de `q`). |
| Mitjà | 5. Resultats de les taxes d'aprenentatge i dels 10000 passos, amb la taula i la conclusió. |
| Ampliació | 6. Pèrdua del bigrama per comptes i la comparació. |

## Criteris d'avaluació

Es fa servir la rúbrica comuna de la unitat ([PLA.md](../PLA.md), apartat «Avaluació»):

| Criteri | En aquesta pràctica |
|---|---|
| Comprovacions del nivell bàsic (4 p.) | Pèrdua inicial ≈ 4,58, sobreajust, validació ≈ 2,50, text generat i probabilitats de `q` |
| Interpretació (3 p.) | Explica per què la pèrdua inicial és $\ln V$ i per què el bigrama no memoritza el lot |
| Experimentació (2 p.) | Mitjà: taula de taxes i conclusió (1 p.). Ampliació: bigrama per comptes i comparació (2 p.) |
| Presentació (1 p.) | Captures llegibles, amb títol i amb la cel·la d'identificació |
