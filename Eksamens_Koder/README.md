# Eksamens Koder

Denne mappe er en samlet, ryddet og reproducerbar version af Kingdomino-projektet.
Formaalet med mappen er at samle den endelige loesning i en struktur, der er lettere at forklare, koere og forsvare til eksamen.

De oprindelige projektmapper er ikke aendret.
Alt i denne mappe er bygget som en selvstaendig arbejdskopi med tydelig opdeling mellem:

- kildefiler og raadata
- lokalt genererede artefakter
- modeller og evaluering
- slutbrugerscripts til scoring og test

## Hovedide

Projektet loeser tre delopgaver:

1. Terraenklassifikation
   Hvert 500x500 board deles op i 25 felter a 100x100 pixels.
   For hvert felt udtraekkes HSV-, SIFT- og HOG-features.
   Disse features bruges af den traenede model til at forudsige terraentypen.

2. Kronegenkendelse
   Kroner findes ved template matching kombineret med HSV-baseret farvehistogram-sammenligning.
   Der bruges altsaa ikke kun template matching alene.

3. Pointberegning og visualisering
   Naar terraen og kroner er fundet, beregnes Kingdomino-scoren ud fra sammenhaengende omraader, kroner og bonusregler.
   Resultatet vises baade som tekst og som en grafisk visning af boardet.

## Hvorfor denne mappe er mere forsvarlig

Et vigtigt maal har vaeret, at projektet ikke bare skulle indeholde loese `.pkl`-filer uden forklaring.
Derfor er mappen bygget op, saa artefakter bliver genereret lokalt fra scripts i samme mappe.

Det betyder:

- `kingdomino_params.json` bliver skabt af `k04_save_exam_params.py`
- `king_domino_final_model.pkl` bliver skabt af `k06_train_exam_model.py`
- traeningsmanifestet bliver bygget lokalt af `k05_prepare_training_data.py`
- der ligger ikke medkopierede modelartefakter i `data/`

Dermed kan du forklare, at:

- `data/` indeholder input og kildemateriale
- `artifacts/` indeholder det, der er genereret af koden
- `outputs/` indeholder resultater fra koersler

## Traenings- og testsplit

Projektet arbejder med et fast split mellem traeningsboards og testboards.

Den officielle traeningsmaengde er:

`1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 48, 49, 52, 55, 57, 58, 59, 60, 64, 66, 67, 70, 71, 72, 74`

Det officielle testsaet er:

`46, 47, 50, 51, 53, 54, 56, 61, 62, 63, 65, 68, 69, 73`

Splittet ligger eksplicit i:

- `k01_dataset_split.py`

Og metadata bliver skrevet ud i:

- `data/ground_truth_dataset/dataset_split.json`
- `data/ground_truth_dataset/training_image_ids.txt`
- `data/ground_truth_dataset/test_image_ids.txt`

Det betyder, at traening og test ikke er skjult i koden, men dokumenteret direkte i projektet.

## Filoversigt

Filerne er nummereret, saa workflowet kan laeses ovenfra og ned.

### `k01_dataset_split.py`

Definerer det officielle split mellem traening og test.
Denne fil er grundlaget for, hvilke boards der maa bruges til modeltraening, og hvilke boards der kun maa bruges til evaluering.

### `k02_kingdomino_exam_common.py`

Faelles kernefunktioner for hele projektet.
Her ligger blandt andet:

- haandtering af stier og filer
- feature-ekstraktion for HSV, SIFT og HOG
- crown detection
- scoreberegning
- bonusregler
- visualisering af board og score

Det er den vigtigste tekniske kernefil i projektet.

### `k03_kingdomino_exam_training.py`

Indeholder traeningslogikken.
Her bygges ground-truth manifest, SIFT-vokabular, feature-dataframe og den endelige SVM-model.

### `k04_save_exam_params.py`

Gemmer parametre til crown detection og board-opsaetning.
Standardoutput er `artifacts/kingdomino_params.json`.

### `k05_prepare_training_data.py`

Bygger det lokale traeningsgrundlag.
Scriptet:

- laeser kildelabels
- filtrerer til den officielle traeningsliste
- opretter lokalt manifest
- gemmer udklippede tiles
- skriver split-metadata

### `k06_train_exam_model.py`

Traener den endelige model lokalt.
Modellen gemmes som:

- `artifacts/king_domino_final_model.pkl`

Scriptet gemmer ogsaa de features, der faktisk blev brugt til traening:

- `data/ground_truth_dataset/training_features_hsv_sift_hog.csv`

### `k07_generate_feature_csv.py`

Genererer en CSV med features for alle 25 felter pr. board.
Denne CSV er lavet til manuel ground truth og videre annotation.

CSV'en indeholder blandt andet:

- `image_id`
- `row`
- `col`
- `tile_index`
- `label`
- HSV-features
- SIFT-histogram
- HOG-features

Kolonnen `label` efterlades tom, saa du selv kan udfylde den.

### `k08_detect_crowns_with_templates.py`

Koerer kun kronedetektionen.
Det er nyttigt, hvis du vil isolere og demonstrere crown detection uden at blande den sammen med modeldelen.

### `k09_score_kingdomino_exam.py`

Det samlede slutscript.
Det er denne fil, der bedst svarer til den endelige brugeroplevelse.

Scriptet:

- laeser et boardbillede
- klassificerer terraen
- finder kroner
- anvender eventuelle terraenkorrektioner
- beregner point
- viser eller gemmer visualisering

### `k10_evaluate_test_set.py`

Koerer den endelige model paa hele det officielle testsaet og gemmer samlede resultater.
Det giver en ensartet maade at evaluere testboards paa uden at koere hvert board enkeltvis.

## Data og mapper

### `data/King Domino dataset/`

Indeholder boardbillederne.
Boards antages at vaere 500x500 pixels og opdeles i 25 felter.

### `data/Templates/`

Indeholder crown templates til kronedetektionen.

### `data/source_labels/ground_truth_manifest_training_source.csv`

Den primære kildefil til traeningslabels.
Det er denne fil, der bruges til at genskabe hele traeningsgrundlaget for de 60 traeningsboards.

### `data/source_labels/all_tiles_with_ground_truth.csv`

Ekstra label-fil.
Den er ikke den primære traeningskilde i den nuvaerende struktur, men den er bevaret som supplerende materiale.

### `data/ground_truth_dataset/`

Lokalt genererede traeningsdata.
Her ligger blandt andet:

- `ground_truth_manifest.csv`
- `processed_tiles/`
- `dataset_split.json`
- `training_features_hsv_sift_hog.csv`

### `artifacts/`

Lokalt genererede artefakter.
Her ligger blandt andet:

- `kingdomino_params.json`
- `king_domino_final_model.pkl`

### `outputs/`

Indeholder resultater fra koersler.
Eksempler:

- crown detection previews
- JSON-resultater
- samlet evaluering af testsaettet
- feature-CSV til manuel annotation

## Hvordan kronedetektionen virker

Kronegenkendelsen bygger paa en kombination af to ideer:

1. Template matching
   Der koeres `cv.matchTemplate(...)` mod flere crown templates og flere skalaer.

2. HSV-histogram-sammenligning
   For hver kandidat sammenlignes farvefordelingen i HSV-rummet med template-farvefordelingen.

En kandidat bliver kun godkendt, hvis:

- template-scoren er hoej nok
- histogram-scoren er hoej nok

Til sidst beregnes en samlet score som kombinerer de to.

Det er vigtigt, fordi det er lettere at forsvare end ren template matching alene:
formen kommer fra templaten, mens farveinformationen bruges som ekstra filter.

## Hvordan terraenklassifikationen virker

For hvert tile udtraekkes tre typer features:

- HSV
  Farveinformation, som er nyttig til at skelne fx vand, mark og graes.

- SIFT
  Lokale keypoint-beskrivelser, som opsummeres i et histogram via et visuelt vokabular.

- HOG
  Struktur- og kantinformation, som kan vaere nyttig til at skelne teksturer.

Den endelige model er en SVM, hvor featuretyperne vaegtes forskelligt.
De bedste vaegte i den nuvaerende loesning er:

- HSV: `0.85`
- SIFT: `0.10`
- HOG: `0.05`

Det afspejler, at farveinformation er den vigtigste kilde i dette projekt, mens SIFT og HOG fungerer som supplerende features.

## Anbefalet workflow

Hvis du vil bygge hele loesningen fra bunden i denne mappe, er den anbefalede raekkefolge:

1. Generer params

```powershell
python k04_save_exam_params.py
```

2. Byg lokalt ground-truth datasaet

```powershell
python k05_prepare_training_data.py
```

3. Traen modellen lokalt

```powershell
python k06_train_exam_model.py
```

4. Koer slutscoringen paa et board

```powershell
python k09_score_kingdomino_exam.py 73
```

5. Evaluer hele testsaettet

```powershell
python k10_evaluate_test_set.py
```

6. Generer feature-CSV til manuel labeling

```powershell
python k07_generate_feature_csv.py
```

## Typiske kommandoer

Koer slutscript uden at aabne billedevindue:

```powershell
python k09_score_kingdomino_exam.py 73 --no-show
```

Koer kun kronedetektion:

```powershell
python k08_detect_crowns_with_templates.py 73 --no-show
```

Evaluer hele testsaettet:

```powershell
python k10_evaluate_test_set.py
```

Evaluer et enkelt testboard med det samme evalueringsscript:

```powershell
python k10_evaluate_test_set.py --images 73
```

Gem score-previews for hele testsaettet:

```powershell
python k10_evaluate_test_set.py --save-previews
```

## Output fra testsaet-evaluering

`k10_evaluate_test_set.py` gemmer som standard i:

- `outputs/test_set_evaluation/test_set_summary.csv`
- `outputs/test_set_evaluation/test_set_results.json`

`test_set_summary.csv` er den hurtige oversigt med fx:

- `image_id`
- `terrain_points`
- `bonus_points`
- `total_points`
- `total_crowns`

`test_set_results.json` er den mere detaljerede version med komplette grids og scoring components.

## Verificeret adfaerd

Den nuvaerende opsaetning er verificeret saaledes:

```powershell
python k09_score_kingdomino_exam.py 73 --no-show
```

giver fortsat:

- `Total points: 129`

Derudover er testsaet-evalueringen koert og gemmer resultater for alle 14 testboards.

## Kort mundtlig forklaring

Hvis du skal forklare projektet kort til eksamen, kan du sige:

"Projektet tager et Kingdomino-board paa 500x500 pixels, splitter det i 25 tiles, udtraekker HSV-, SIFT- og HOG-features til terraenklassifikation, finder kroner med en kombination af template matching og HSV-histogrammer, og beregner derefter den endelige Kingdomino-score med bonusregler og visualisering. Traening og test er holdt adskilt via et fast board-split, og modelartefakter bliver genereret lokalt af projektets egne scripts."
