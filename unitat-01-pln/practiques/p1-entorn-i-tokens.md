# Pràctica 1. Entorn, corpus i tokens

## Objectius

- Preparar l'entorn de treball: Python 3.12, PyTorch i VS Code.
- Executar els tests de la unitat amb pytest, des de VS Code i des del terminal.
- Explorar el corpus i comprovar com el tokenitzador converteix text en números.
- Generar un lot d'entrenament i entendre la relació entre `x` i `y`.

Abans de començar, llig l'[apunt 0](../apunts/00-peces-d-un-transformer.md) (el mapa de les peces d'un Transformer) i l'[apunt 1](../apunts/01-del-text-als-numeros.md).

## Requisits

- Portàtil amb Linux i uns **1,5 GB** (gigabytes) **lliures** de disc: el paquet de PyTorch per a CPU (*Central Processing Unit*, el processador principal) són 223 MB (megabytes) de descàrrega, i l'entorn complet ocupa uns 1,2 GB.
- **Python 3.12.** Comprova-ho amb `python3.12 --version`. En Ubuntu 24.04 ja ve instal·lat. Cal també el paquet `python3.12-venv`, que permet crear entorns virtuals (`sudo apt install python3.12-venv`; `sudo` executa l'ordre com a administrador i `apt` és l'instal·lador de paquets d'Ubuntu).
- **VS Code** amb les extensions *Python* i *Jupyter* de Microsoft.
- Connexió a Internet per a la instal·lació.

!!! warning "Fes els passos 1 i 2 a casa, abans de la sessió"
    La descàrrega de PyTorch pot tardar molt si tota la classe baixa alhora.

## Temps estimat

- Passos 1 i 2 (a casa): depén de la connexió. Cal baixar uns 225 MB només de PyTorch.
- Passos 3 a 7 (a classe): 35 minuts.
- Nivell mitjà i ampliació (fora de classe): 30 minuts.

## Passos

### Pas 1. Baixar el codi

1. Baixa el zip de la unitat des de la portada de la web: [unitat-01-pln-codi.zip](../unitat-01-pln-codi.zip).
2. Descomprimeix-lo i obri la carpeta en VS Code (*File > Open Folder…*):

```bash
cd ~/Baixades            # o la carpeta on l'hages baixat
unzip unitat-01-pln-codi.zip
code unitat-01-pln
```

**Comprovació:** en l'explorador de VS Code veus les carpetes `codi/` i `dades/`.

### Pas 2. Crear l'entorn i instal·lar les dependències

Obri un terminal en VS Code (*Terminal > New Terminal*). S'obrirà en la carpeta `unitat-01-pln`.

Un **entorn virtual** (*virtual environment*, venv) és una carpeta (ací, `.venv`) amb una còpia de Python i les biblioteques d'aquest projecte, separades de les del sistema. `pip` (*package installer for Python*) és l'instal·lador de biblioteques de Python. Crea l'entorn virtual i activa'l:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

Instal·la PyTorch amb **una** de les dues opcions. Una GPU (*Graphics Processing Unit*, targeta gràfica) NVIDIA pot accelerar molt l'entrenament; la majoria de portàtils no en tenen:

=== "Sense GPU NVIDIA (la majoria)"

    ```bash
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    ```

=== "Amb GPU NVIDIA"

    Primer comprova que el controlador funciona: l'ordre `nvidia-smi` (*NVIDIA System Management Interface*) ha de mostrar la teua GPU. Després:

    ```bash
    pip install torch
    ```

    En Linux, aquest paquet ja inclou CUDA (*Compute Unified Device Architecture*, el programari de NVIDIA per a fer càlculs en la GPU) i baixa diversos GB. Si en el pas de comprovació ix `False`, tria la versió de CUDA adequada en el selector de [pytorch.org](https://pytorch.org/get-started/locally/).

Després instal·la la resta:

```bash
pip install -r codi/requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**Comprovació:** l'última ordre mostra la versió de PyTorch i si hi ha GPU. En un portàtil sense GPU ix una cosa com:

```text
2.16.0+cpu False
```

El número de versió pot ser més nou. Amb GPU NVIDIA ha d'eixir `True`.

!!! tip "Cada vegada que obris un terminal nou"
    Activa l'entorn amb `source .venv/bin/activate`. Ho sabràs perquè el *prompt* (el text que el terminal mostra abans de cada ordre, com `usuari@equip:~$`) comença per `(.venv)`.

### Pas 3. Configurar VS Code

1. Prem ++ctrl+shift+p++, escriu *Python: Select Interpreter* i tria el de `.venv` (`./.venv/bin/python`). L'**intèrpret** és el programa Python que executarà el codi.
2. Obri `codi/p1-entorn-i-tokens.ipynb`. Fes clic en *Select Kernel* (dalt a la dreta) i tria també `.venv`. El ***kernel*** és el procés de Python que executa les cel·les del *notebook*.
3. Executa la primera cel·la (++shift+enter++).

**Comprovació:** la cel·la mostra el teu usuari, la data i les versions:

```text
Usuari: el-teu-usuari
Data: 2026-12-17 13:50
Python: 3.12.14 | PyTorch: 2.16.0+cpu | CUDA: False
```

Aquesta cel·la d'identificació ha d'aparéixer en les captures del lliurament.

### Pas 4. Executar els tests

Els tests comproven que el codi de la unitat funciona en el teu equip.

**Des de VS Code:**

1. Fes clic en la icona del matràs (*Testing*) de la barra lateral esquerra.
2. Fes clic en *Configure Python Tests*, tria **pytest** i després la carpeta **codi**.
3. Fes clic en el botó ▷ (*Run Tests*).

**Des del terminal:**

```bash
cd codi
pytest -v
```

**Comprovació:** els 16 tests passen. En VS Code apareixen amb un ✓ verd, i en el terminal l'última línia diu:

```text
============================== 16 passed in 9.76s ==============================
```

El temps serà diferent en el teu equip.

!!! warning "Si VS Code no troba els tests"
    Comprova que has triat l'intèrpret de `.venv` (pas 3). Si encara no ix res, obri la paleta (++ctrl+shift+p++) i executa *Python: Configure Tests* una altra vegada.

### Pas 5. El corpus i el vocabulari

Executa la cel·la del pas 5 del *notebook*.

**Comprovació:**

- El corpus té **2.518.408** caràcters i comença per «Desperezóse la inmensa vega…».
- El vocabulari té **98** caràcters.

### Pas 6. Codificar i descodificar

1. Completa el `# TODO:` amb el teu nom i cognoms, i executa la cel·la.
2. Executa la cel·la següent, que intenta codificar un text amb `€`.

**Comprovació:**

- El teu nom es converteix en una llista de números i, en descodificar-la, recuperes exactament el mateix text.
- El text amb `€` dona l'error `Caràcters que no són en el vocabulari: ['€']`.

!!! note "Si el teu nom dona error"
    El vocabulari només té els caràcters que apareixen en el corpus. Per exemple, no hi ha `ç` ni `·`. Si el teu nom en té, explica en el lliurament per què dona error.

### Pas 7. Un lot d'entrenament

Executa la cel·la del pas 7.

**Comprovació:** amb la llavor 1337, `x` i `y` tenen forma `(4, 8)`, i cada `y` és el seu `x` desplaçat un caràcter:

```text
'o, en la' -> ', en la '
'ombre de' -> 'mbre de '
'ons? ¿Pe' -> 'ns? ¿Pes'
's iba ha' -> ' iba hac'
```

### Nivell mitjà. Els caràcters més freqüents

Completa el `# TODO:` de la cel·la «Nivell mitjà» perquè `top` continga els 15 caràcters més freqüents (pista: `counts.most_common`).

**Comprovació:** el gràfic de barres mostra l'espai en primer lloc, amb més de 400.000 aparicions, seguit de `a` i `e`.

En el lliurament, respon: quines lletres hi ha entre les més freqüents? Per què l'espai és el primer?

### Ampliació. Tokens per paraules

La cel·la «Ampliació» separa el text en paraules. Completa el `# TODO:` per a comptar quantes paraules diferents apareixen **una sola vegada** (en lingüística se'n diu *hapax*).

**Comprovació:**

```text
Vocabulari de paraules: 53137
Tokens amb paraules: 430103 | tokens amb caràcters: 2518408
Paraules que apareixen una sola vegada: 30038
```

En el lliurament, raona amb aquestes xifres:

- Per què és un problema un vocabulari de 53.137 tokens, si el comparem amb el de 98?
- Què passa amb les 30.038 paraules que només apareixen una vegada? El model les podria aprendre?
- Què li passaria al model amb una paraula que no ha vist mai?

## Comprovació

Al final de la pràctica has de tindre:

- [ ] L'entorn creat, amb la versió de PyTorch mostrada.
- [ ] Els 16 tests en verd.
- [ ] El corpus de 2.518.408 caràcters i un vocabulari de 98.
- [ ] El teu nom codificat i descodificat.
- [ ] Un lot de forma `(4, 8)` descodificat.

## Lliurament

Un PDF (document en format *Portable Document Format*) amb les captures següents, cadascuna amb un títol i 1–3 línies d'explicació. Data límit: **dijous 7 de gener de 2027**.

| Nivell | Captures |
|---|---|
| Bàsic | 1. Terminal amb la versió de PyTorch (pas 2), on es veja el teu usuari en el *prompt*. |
| | 2. Panell *Testing* de VS Code amb els 16 tests en verd (pas 4). |
| | 3. Cel·les d'identificació i dels passos 5, 6 i 7 del *notebook*. |
| Mitjà | 4. El gràfic de caràcters i la resposta a les preguntes. |
| Ampliació | 5. L'eixida de la cel·la de paraules i el raonament. |

## Criteris d'avaluació

Es fa servir la rúbrica comuna de la unitat ([PLA.md](../PLA.md), apartat «Avaluació»):

| Criteri | En aquesta pràctica |
|---|---|
| Comprovacions del nivell bàsic (4 p.) | Versió de PyTorch, 16 tests en verd, 2.518.408 caràcters, 98 en el vocabulari i un lot `(4, 8)` |
| Interpretació (3 p.) | Explica per què `y` és `x` desplaçat i què és el vocabulari. Si el teu nom dona error, n'explica la causa |
| Experimentació (2 p.) | Mitjà: gràfic i preguntes (1 p.). Ampliació: comparació amb paraules raonada (2 p.) |
| Presentació (1 p.) | Captures llegibles, amb títol i amb la cel·la d'identificació |
