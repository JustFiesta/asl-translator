# Moduł `vision` — preprocessing obrazu odporny na tło (AiPO)

## Kontekst

CNN (`src/model/classifiers/cnn.py`) rozróżnia znaki tylko na jednolitym jasnym tle,
bo Sign Language MNIST ma prawie jednolite tło. Obecny pipeline kamery
(`src/inference/camera.py::_crop_to_feature`) robi tylko: wycięcie bbox z landmarków
→ skala szarości → resize 28×28 → /255. Tło trafia do modelu bez zmian.

Wcześniejsze próby (CLAHE, wyrównanie histogramu, gamma) nie pomogły. Powód:
stosowano je **po** zmniejszeniu do 28×28 i do **całego** wycinka. Wzmacniały więc
też fakturę tła, a w 28×28 tło i dłoń zlewają się w kilka pikseli. Problem to
różnica domen (tło), a nie oświetlenie. Dlatego najważniejszy krok to
**segmentacja w pełnej rozdzielczości, przed zmniejszeniem**. Normalizacja ma sens
dopiero potem i tylko na pikselach dłoni.

Przyjęte założenia: segmentacja przez kolor skóry YCrCb + Otsu; augmentacja tylko
fotometryczna. Moduł jest zaimplementowany w `src/vision/` (testy: `tests/vision/`).
Stałe `B = 169` oraz momenty dłoni (średnia 145, odchylenie 41) policzono z
`sign_mnist_train.csv`.

## Proponowany pipeline (inferencja, pełna rozdzielczość → 28×28)

1. **ROI z MediaPipe** (już istnieje: `_landmarks_to_bbox`). Wycinek z marginesem
   w kolorze BGR, jeszcze przed konwersją do skali szarości.
2. **Wyostrzenie (unsharp masking) na obrazie 28×28**:
   `out = img + amount·(img − Gauss(img, σ))`, domyślnie σ = 1 px i amount = 1.
   Zmniejszenie metodą `INTER_AREA` uśrednia kontur dłoni i przerwy między palcami.
   Wzmocnienie wysokich częstotliwości przywraca kontrast krawędzi. Krok działa
   **na końcu**, już po zmniejszeniu, bo tam krawędzie są rozmyte, a szum matrycy
   został uśredniony i nie zostanie wzmocniony. Wcześniej był tu filtr medianowy na
   ROI. Rozmywał krawędzie, więc został przeniesiony do wnętrza kroku 3 i służy
   wyłącznie do liczenia maski.
3. **Segmentacja skóry w YCrCb + Otsu** (na kopii ROI wygładzonej medianą 5×5, która
   nie trafia do modelu):
   - konwersja BGR → YCrCb; używamy kanału **Cr**, bo kolor skóry ma w nim wąski
     zakres i prawie nie zależy od jasności (Y);
   - **próg Otsu na Cr** liczony dla każdego ROI osobno, więc dopasowuje się do
     oświetlenia i odcienia skóry. Bezpiecznik: przecięcie z ustalonym zakresem
     Cr∈[133,173], Cb∈[77,127];
   - opcjonalnie **adaptacja do osoby**: średnia/odchylenie Cr/Cb z małego otoczenia
     punktów landmarków (wiemy, że tam jest skóra). Daje to dynamiczny zakres zamiast
     stałego.
4. **Morfologia maski**: otwarcie (usuwa drobne fałszywe piksele), potem zamknięcie
   (zalewa dziury między palcami i odbicia). Zostaje **największa składowa spójna**
   (`connectedComponentsWithStats`) albo ta, która zawiera najwięcej landmarków.
   Na koniec wypełnienie dziur (floodFill od brzegu).
5. **Ograniczenie maski otoczką landmarków**: iloczyn z dylatowaną `convexHull`
   21 punktów. Usuwa skórę spoza dłoni (twarz, przedramię) i beżowe tło.
6. **Wygładzenie krawędzi maski**: rozmycie Gaussa maski (feathering). Bez tego
   po resize do 28×28 powstają ostre schodki, których w datasecie nie ma. !!!
7. **Podmiana tła**: `out = mask·gray + (1−mask)·B`, gdzie `B` to **mediana jasności
   tła w datasecie**, policzona raz z ramek obrazów treningowych (brzegowe piksele
   28×28). Jednolity szary na sztywno odbiega od rozkładu w datasecie.
8. **Normalizacja fotometryczna tylko dłoni**: rozciągnięcie min-max albo
   dopasowanie średniej/odchylenia pikseli dłoni do statystyk dłoni z datasetu
   (dopasowanie histogramów lub momentów). To ta sama idea co nieudane
   wcześniej CLAHE/gamma, ale liczona **tylko pod maską**, więc nie wzmacnia tła.
9. **Resize do 28×28** z `INTER_AREA` (antyaliasing) → wektor 784 w [0,1]. !!!

## Trening

- Obrazy datasetu mają już jednolite tło, więc segmentacja nie jest potrzebna, a dane
  uczące zostają bez zmian. Zgodność przestrzeni cech zapewnia krok 9 po stronie
  inferencji: dopasowuje jasność dłoni z kamery do statystyk datasetu, więc istniejące
  modele nie wymagają przeuczenia.
- **Augmentacja fotometryczna** (`--augment`, tylko CNN, nowe losowanie w każdej epoce): jasność ±20%,
  kontrast ×[0.8,1.2], gamma [0.7,1.4], szum Gaussa σ≤0.03, rozmycie Gaussa σ≤1,
  lekki gradient oświetlenia (winietowanie lub liniowy). Symuluje warunki kamery,
  a tła nie zmienia, zgodnie z decyzją.
- Niezaimplementowane, do rozważenia: lekka geometria (obrót ±10°, skala ±10%, przesunięcie ±2 px). Kompensuje
  różnice w kadrowaniu między krokiem 8 a datasetem.

## Struktura modułu

```
src/vision/
├── protocol.py    # HandPreprocessor Protocol: (roi_bgr, landmarks) -> (28×28, mask)
├── filters.py     # unsharp_mask (krok 2), median dla maski (3), feather (6)
├── segment.py     # skin_mask_ycrcb_otsu, refine_mask (morfologia, CC), hull_mask (3–5)
├── compose.py     # replace_background, center_and_pad (7–8)
├── normalize.py   # normalize_hand_intensity (9) — wspólne dla train/infer
├── augment.py     # augmentacja fotometryczna (tylko trening)
└── pipeline.py    # VisionPipeline: łańcuch kroków, konfigurowalny
```
Integracja: `CameraSource(preprocessor=VisionPipeline())` przekazuje ROI w pełnej
rozdzielczości i landmarki do pipeline'u. Bez preprocessora działa dotychczasowy
`_crop_to_feature`, co pozwala porównać oba warianty.

## Użycie

```shell
# trening CNN z augmentacją fotometryczną
uv run python main.py train --classifier cnn --model artifacts/cnn.keras --augment
# inferencja z kamery z usuwaniem tła
uv run python main.py infer --source camera --model artifacts/cnn.keras --vision
```
Zależności: tylko OpenCV i NumPy, już są w projekcie, więc `pyproject.toml` bez zmian.

## Debugowanie kroków osobno

`--vision STEPS` włącza tylko wybrane kroki (`--vision` bez argumentu = wszystkie,
brak flagi = stary pipeline). Krok 10 (resize) działa zawsze. Na podglądzie kamery
widać aktywne kroki, a okno „Vision mask” pokazuje bieżącą maskę dłoni.

```shell
uv run python main.py infer --source camera --model artifacts/cnn.keras --vision 1
uv run python main.py infer --source camera --model artifacts/cnn.keras --vision 1-3
uv run python main.py infer --source camera --model artifacts/cnn.keras --vision 1,5,7
```

Zależności między krokami:

| Krok | Sam w sobie | Wymaga |
|------|-------------|--------|
| 1 ROI | daje to samo wejście co stary pipeline (punkt odniesienia) | — |
| 2 wyostrzenie 28×28 | wzmacnia krawędzie na wejściu modelu | — |
| 3 skóra YCrCb+Otsu | tworzy maskę, ale wejścia modelu nie zmienia | — |
| 4 morfologia | czyści maskę | 3 |
| 5 otoczka landmarków | przycina maskę z kroku 3; bez 3 sama staje się maską | landmarki |
| 6 wygładzenie krawędzi | miękkie krawędzie przy podmianie tła | 7 |
| 7 podmiana tła | tło = 169 | maska (3 lub 5) |
| 8 kadrowanie do maski | wyśrodkowanie i dopełnienie | maska (3 lub 5) |
| 9 normalizacja jasności dłoni | dopasowanie do statystyk datasetu | maska (3 lub 5) |

Kroki 3–5 widać tylko w oknie maski. Na wejście modelu wpływają dopiero razem z 7, 8
lub 9. Kroki działają wyłącznie podczas inferencji, więc każdą kombinację można
sprawdzić na tym samym modelu. Ponowny trening jest potrzebny tylko przy zmianie
`--augment`.

## Weryfikacja

- Testy jednostkowe na syntetycznych obrazach (`tests/vision/`), np. „dłoń” w kolorze
  skóry na tle z szachownicy: maska ma IoU > 0.9, tło po podmianie = `B`.
- Eksperyment ablacyjny do sprawozdania: nagrany zestaw klatek dla kilku liter
  na 3 typach tła (jednolite, biurowe, beżowe/drewniane), porównanie dokładności CNN
  bez pipeline'u, z krokami 3–7 i z pełnym pipeline'em (+ augmentacja w treningu).
- Ryzyka: beżowe tło lub drewno o barwie skóry (łagodzi krok 5), silne kolorowe
  oświetlenie przesuwające Cr (łagodzi adaptacja z landmarków w kroku 3).
