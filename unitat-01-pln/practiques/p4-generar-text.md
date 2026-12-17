# Pràctica 4. Corbes, generació i reflexió

## Objectius

- Dibuixar i interpretar les corbes de pèrdua del bigrama i del GPT.
- Provocar el sobreajust i reconéixer-lo en les corbes.
- Controlar la generació amb la temperatura i el *top-k*.
- Reflexionar sobre els límits, els biaixos, les llicències i el consum del model.

Abans de començar, llig l'[apunt 4](../apunts/04-entrenar-i-generar.md).

## Requisits

- Les pràctiques [2](p2-bigrames.md) i [3](p3-gpt.md) fetes. Necessites els fitxers `gpt.pt`, `losses-gpt.csv` i `losses-bigram.csv` en la carpeta `codi/`.
- El *notebook* `codi/p4-generar-text.ipynb`.

## Temps estimat

- Passos 1 a 4 (a classe): 35 minuts. El pas 2 tarda uns 2 minuts.
- Nivell mitjà (fora de classe): 30 minuts, dels quals uns 18 són d'entrenament.
- Ampliació (fora de classe): entre 1 i 2 hores.

## Passos

### Pas 1. Corbes de pèrdua

Executa la cel·la d'identificació i la del pas 1.

**Comprovació:** el gràfic s'ha d'assemblar a aquest:

![Corbes de pèrdua del bigrama i del GPT. Les dues comencen prop de 4,585. El GPT baixa fins a 1,5 i el bigrama, fins a 2,5. En cada model, les corbes d'entrenament i validació quasi coincideixen.](../img/corbes-entrenament.png)

En el lliurament, respon:

- Quin model aprén més i més de pressa?
- Hi ha sobreajust? Com ho saps?

### Pas 2. Provocar el sobreajust

La cel·la del pas 2 entrena el GPT, sense *dropout*, amb només 20.000 caràcters durant 1000 passos.

**Comprovació:**

```text
pas    0 | entrenament 4.6554 | validació 4.6544 |     3 s
pas  250 | entrenament 1.9436 | validació 2.1744 |    31 s
pas  500 | entrenament 1.2472 | validació 2.2766 |    58 s
pas  750 | entrenament 0.5795 | validació 2.9684 |    86 s
pas 1000 | entrenament 0.3118 | validació 3.6923 |   114 s
```

En el lliurament, respon:

- En quin pas la pèrdua de validació és mínima?
- Què li passa al model a partir d'aquest pas?
- Quin punt de control guardaria `train.py`?

### Pas 3. Temperatura i *top-k*

La cel·la del pas 3 genera tres mostres que comencen per «La barraca», amb temperatures 0,5, 1,0 i 1,5. Totes fan servir la mateixa llavor (*seed*, el número que fixa els valors aleatoris), perquè la comparació siga justa. `top_k=5` vol dir que en cada pas només es pot triar entre els 5 caràcters més probables (apunt 4, secció 4.7). Després completa el `# TODO:` per a generar també amb `top_k=5` i amb `temperature=0.8, top_k=20`.

**Comprovació:** amb el model de referència ix:

```text
--- temperatura 0.5
La barraca con el cama que la esparteza de agua, como si se entre el amado de la hora de la cabeza. Su mujer, entre la mujer estaba ella y la preparanza de la casa recordad de los partes de la palabra de la pro
--- temperatura 1.0
La barraca, con todo asaltar la varanza para que hacía, que tragaba la ademasia en para el pasón de los mujeres tones. No todos llejaba a la luz parente, bajando este de los daros por el amigo para ser contar c
--- temperatura 1.5
La barracada brut, y asque aún miró; compaba que hacía, que trago dola ademasilia que vestar bótu esto que la entonvolvía al hombcos de aquella: éstentos bajarés, que devulvía; más. Podín, la ruidosolitada a po
--- {'top_k': 5}
La barraca, con todo al tranquerido.
Lo que esparecía en el tranquilla presión para la estarle, y esto de punto de extendido esto y señor la puerta en la barca.
Según de lo día la puerta amigarrantes de su angu
--- {'temperature': 0.8, 'top_k': 20}
La barraca, con la enaraba arte su abandona con el camino de la llega y de los pies de los parecían enferme de la noche.
La mujercipa: la laguna parena: en la casa reconocidad; pero lo hermano para ser contar c
```

- **A 0,5**, el text és més previsible i té més paraules reals.
- **A 1,5**, apareixen paraules inventades i caràcters estranys.

Els teus textos seran diferents, perquè el teu model no és idèntic. En el lliurament, explica les diferències que veus entre les mostres a partir de la fórmula de l'apunt 4.

### Pas 4. Reflexió

Respon les quatre preguntes de la cel·la de text del pas 4. Executa la cel·la següent per a saber quant ha tardat el teu entrenament.

**Comprovació:** la cel·la mostra els passos, el temps i la validació final del teu entrenament:

```text
Passos: 3000 | temps: 7.7 min | validació final: 1.5096
```

Les respostes han de ser concretes. Per exemple, per al biaix, copia el fragment de la mostra o del corpus on el veus.

### Nivell mitjà. Canviar un hiperparàmetre

1. **Guarda una còpia de les pèrdues actuals.** El nou entrenament sobreescriu `losses-gpt.csv` i `gpt.pt`:

    ```bash
    cp losses-gpt.csv losses-gpt-context64.csv
    cp gpt.pt gpt-context64.pt
    ```

2. **Canvia un sol valor en `config.py`.** Per exemple, `BLOCK_SIZE = 128` (el context: quants caràcters anteriors pot veure el model).
3. **Entrena:** `python train.py`.
4. **Compara les dues corbes de validació** amb la cel·la «Nivell mitjà». Completa el `# TODO:` amb el nom del canvi.
5. **Torna a deixar el valor original en `config.py`.**

**Comprovació:** amb `BLOCK_SIZE = 128`, en el portàtil de referència:

```text
Model: gpt | paràmetres: 833,378 | dispositiu: cpu
...
pas  3000 | entrenament 1.3403 | validació 1.4171 | 1054.2 s  (guardat)

Temps total: 17.6 min (351 ms per pas)
Millor pèrdua de validació: 1.4171 -> gpt.pt
```

Comparat amb la configuració de classe (validació 1,5096, 7,7 min, 154 ms per pas), la validació millora un poc, però l'entrenament tarda més del doble. El nombre de paràmetres només puja de 825.186 a 833.378: els 8.192 de més són de l'*embedding* de posició.

En el lliurament, fes una taula amb aquestes dades per als dos entrenaments: validació final, temps total i temps per pas. Afig-hi una mostra de text de cadascun i la teua conclusió: compensa el temps extra?

### Ampliació. El teu propi corpus

Entrena el model amb un altre text.

**1. Tria un text amb una llicència clara.** Pots fer servir:

- **Clàssics valencians en Viquitexts.** Els textos de [Viquitexts](https://ca.wikisource.org/) es publiquen amb llicència CC BY-SA 4.0 (*Creative Commons*: cal citar la font, BY, i compartir el que en derives amb la mateixa llicència, SA de *share alike*), i les obres d'autors morts fa més de 80 anys són de domini públic. Per exemple:
    - [Eduard Escalante](https://ca.wikisource.org/wiki/Autor:Eduard_Escalante_i_Mateu), sainets.
    - [Josep Bernat i Baldoví](https://ca.wikisource.org/wiki/Autor:Josep_Bernat_i_Baldov%C3%AD), teatre i poesia festiva.
    - [Teodor Llorente](https://ca.wikisource.org/wiki/Autor:Teodor_Llorente_Olivares), poesia.
    - [Constantí Llombart](https://ca.wikisource.org/wiki/Autor:Constant%C3%AD_Llombart).
- **El [Projecte Gutenberg](https://www.gutenberg.org/).** Fes servir només obres d'autors morts abans de 1946: a Espanya, una obra passa a domini públic 80 anys després de la mort de l'autor, si aquest va morir abans de 1987.
- **Textos teus**, o d'algú que t'haja donat permís.

**2. Copia el text en `dades/el-meu-corpus.txt`**, amb la codificació UTF-8 (*Unicode Transformation Format, 8 bits*: la manera estàndard de guardar accents i altres caràcters en un fitxer de text; és la que fan servir per defecte VS Code i la majoria d'editors en Linux). Lleva portades, índexs i notes que no siguen part de l'obra.

**3. Anota en `dades/README.md`** el títol, l'autor, l'adreça d'on l'has tret i la llicència.

**4. Comprova el corpus** amb la cel·la «Ampliació» del *notebook*. Mostra els caràcters, el vocabulari i la pèrdua inicial esperada.

**5. Entrena i genera:**

1. Guarda el model anterior: `cp gpt.pt gpt-blasco.pt`.
2. En `config.py`, canvia `DATA_PATH` perquè apunte a `el-meu-corpus.txt`.
3. Executa `python train.py` i, després, `python generate.py`.
4. Torna a deixar `DATA_PATH` com estava.

!!! warning "Com més text, millor"
    Moltes obres en Viquitexts són curtes. Recorda el pas 2: amb 20.000 caràcters el model sobreajusta de seguida. Ajunta diverses obres fins a arribar, si pots, a uns quants centenars de milers de caràcters. Vigila també la corba de validació.

**Comprovació:**

- La pèrdua inicial està prop de $\ln V$ del teu vocabulari.
- La validació baixa.
- El text generat imita el teu corpus.

En el lliurament, compara el resultat amb el model de Blasco Ibáñez: la mida del corpus, el vocabulari, la validació final i les mostres.

!!! note "Alternativa: BPE"
    En comptes d'un corpus propi, pots investigar la tokenització BPE (*Byte Pair Encoding*, codificació per parells de bytes), la que fan servir els models com GPT per a tindre tokens que són trossos de paraula. Explica com funciona i programa'n una versió senzilla: fusionar repetidament el parell de tokens més freqüent. Aplica-la a una frase del corpus.

## Comprovació

- [ ] Corbes del bigrama i del GPT, sense sobreajust.
- [ ] Sobreajust provocat: la validació puja mentre l'entrenament baixa.
- [ ] Mostres amb tres temperatures i amb *top-k*.
- [ ] Les quatre preguntes de reflexió respostes.

## Lliurament

Un PDF amb les captures següents, cadascuna amb un títol i 1–3 línies d'explicació. Data límit: **dijous 7 de gener de 2027**.

| Nivell | Captures |
|---|---|
| Bàsic | 1. Cel·la d'identificació i corbes (pas 1), amb les respostes. |
| | 2. Cel·la del sobreajust (pas 2), amb les respostes. |
| | 3. Mostres amb temperatura i *top-k* (pas 3), amb l'explicació. |
| | 4. Reflexió (pas 4) i temps del teu entrenament. |
| Mitjà | 5. Comparació de les corbes, taula i conclusió. |
| Ampliació | 6. Font i llicència del corpus, entrenament, mostres i comparació. O bé el BPE explicat i provat. |

## Criteris d'avaluació

Es fa servir la rúbrica comuna de la unitat ([PLA.md](../PLA.md), apartat «Avaluació»):

| Criteri | En aquesta pràctica |
|---|---|
| Comprovacions del nivell bàsic (4 p.) | Corbes, sobreajust provocat, mostres amb temperatura i *top-k*, i temps d'entrenament |
| Interpretació (3 p.) | Reconeix el sobreajust, explica la temperatura amb la fórmula i respon la reflexió amb exemples concrets |
| Experimentació (2 p.) | Mitjà: un hiperparàmetre canviat i comparat (1 p.). Ampliació: corpus propi amb llicència documentada, o BPE (2 p.) |
| Presentació (1 p.) | Captures llegibles, amb títol i amb la cel·la d'identificació |
