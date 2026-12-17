# AGENTS.md

Instruccions per a l'assistent d'IA que treballa en aquest repositori.

## Projecte

Apunts i pràctiques d'una assignatura, en Markdown, perquè els alumnes els consulten al repositori.

- Assignatura i nivell: Programació d'Intel·ligència Artificial
- Què saben ja els alumnes: Python, sklearn, pandas, keras, Jupyter notebooks
- Equips disponibles: portàtils, alguns sense GPU, i normalment 16 GB de RAM
- Sistema operatiu: Linux

## Estructura del repositori

- S'utilitzarà Zensical i Github Actions per a publicar-ho Github Pages.

```
README.md              Índex general per a l'alumne
AGENTS.md              Aquest fitxer
unitat-01-pln/
  PLA.md               Índex, decisions i estat de la unitat
  apunts/              01-nom.md, 02-nom.md...
  practiques/          p1-nom.md, p2-nom.md...
  codi/                Codi Python de la unitat
  dades/               Corpus xicotets i la seua procedència
  img/                 Imatges
```

Noms de fitxer i carpeta en minúscules, amb guions, sense accents ni espais.

## Manera de treballar

1. Abans d'escriure, llig el `PLA.md` de la unitat.
2. Fes només l'apartat que se t'ha demanat. No avances els següents.
3. Si l'apartat és nou, proposa primer un esquema i espera el vistiplau.
4. Escriu i executa el codi abans d'explicar-lo en els apunts.
5. En acabar, actualitza l'estat en `PLA.md` i digues què has comprovat i què no.
6. No faces `git commit` ni `git push` si no se't demana.

## Llengua i estil

- Valencià, formal però fàcil d'entendre.
- Dona primer la intuïció, després un exemple numèric menut, després la fórmula i al final el codi.
- Defineix cada terme la primera vegada. Posa el terme anglés entre parèntesis: "atenció (*attention*)".
- No dones res per sabut. Explica cada concepte matemàtic o tècnic la primera vegada que apareix, amb un exemple numèric xicotet: logaritme, exponencial, gradient, *softmax*, producte escalar, mitjana, variància…
- Aclareix cada sigla, abreviatura o lletra la primera vegada que apareix: GPU, CUDA, CSV, MLP, ReLU… També les lletres dels comentaris de forma, per exemple `# (B, T)`: B = nombre de fragments del lot, T = longitud de cada fragment.
- Noms de variables i funcions en anglés. Comentaris del codi en valencià.

## Markdown

- Compatible amb Zensical. Un sol H1 per fitxer.
- Caixes destacades amb la sintaxi de Zensical: `!!! note "Títol"`, `!!! warning`, `!!! tip`…, amb el contingut sagnat 4 espais.
- L'entorn virtual no va dins del repositori: Zensical el recorreria i la construcció no acabaria.
- Blocs de codi amb el llenguatge indicat. Enllaços interns relatius.
- Fórmules amb `$...$` i `$$...$$`. Diagrames amb Mermaid.
- Tota imatge porta text alternatiu.

## Plantilla d'apunts

Objectius > Idea clau > Explicació amb exemples > Errors freqüents > Resum > Autoavaluació

## Plantilla de pràctiques

Objectius > Requisits > Temps estimat > Passos > Comprovació > Lliurament > Criteris d'avaluació

- Cada pas té un resultat que l'alumne pot comprovar.
- Tres nivells: bàsic, mitjà i ampliació.
- Els buits del codi de l'alumne es marquen amb `# TODO:`.

## Codi

- El llenguatge, les biblioteques i les restriccions tècniques de cada unitat són en el seu `PLA.md`.
- Cap dependència nova sense preguntar.
- Tot ha de funcionar en els equips disponibles indicats dalt.
- Claredat abans que rendiment: és codi per a aprendre.

## Comprovacions obligatòries

- El codi dels apunts s'ha executat i les eixides mostrades són reals. No inventes resultats ni temps.
- Les pràctiques es poden completar seguint només els passos escrits.
- Els enllaços interns funcionen.
- Es compleixen també les comprovacions pròpies de la unitat, indicades en `PLA.md`.

## Prohibit

- Posar solucions, exàmens o dades personals d'alumnes en aquest repositori. Van en un repositori privat.
- Inventar referències, enllaços o dades. Si hi ha dubte, escriu `[REVISAR]`.
- Usar textos o imatges sense llicència clara. Anota font i llicència en `dades/README.md`.
- Pujar a Git pesos del model (`*.pt`), entorns virtuals o fitxers grans.
