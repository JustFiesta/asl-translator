# Moduł `src/vision` — ściąga na obronę

Rozszerzenie projektu ASL translator na przedmiot *Analiza i przetwarzanie obrazów*.
Baza (z innego przedmiotu): kamera → MediaPipe wykrywa dłoń → wycinek 28×28 w skali
szarości → klasyfikator SVC / Random Forest / CNN.

**Co dodaliśmy:** trzy elementy stricte z przetwarzania obrazu + narzędzie do pomiaru.

| Element | Plik | Flaga CLI | Po co |
|---|---|---|---|
| Preprocessing (normalizacja oświetlenia, odszumianie) | `src/vision/preprocess.py` | `--preprocess` | odporność na światło i szum kamery |
| Segmentacja dłoni od tła | `src/vision/segment.py` | `--segment` | usunięcie tła, którego nie było w danych treningowych |
| Grad-CAM | `src/vision/gradcam.py` | `-d / --debug` | pokazuje, na które piksele patrzy CNN |
| Benchmark odporności | `src/vision/bench.py` | tryb `bench` | liczbowo pokazuje efekt preprocessingu |

---

## 1. Problem, który rozwiązujemy

Zbiór Sign Language MNIST to zdjęcia dłoni na **jednolitym tle**, w **równym
oświetleniu**. Kamera w laboratorium daje: tło z meblami / twarzą, cienie, zmienną
jasność, szum matrycy. Model widzi wtedy inne obrazy niż przy treningu
(*domain shift*) i myli litery. Dodane moduły zbliżają obraz z kamery do obrazów
treningowych i pozwalają to zmierzyć oraz zobaczyć.

## 2. Przepływ danych (kamera → litera)

```
klatka BGR z kamery
  │  MediaPipe: 21 punktów dłoni → kwadratowy bbox          camera.py: _landmarks_to_bbox
  ▼
wycinek BGR (crop)
  │  [--segment] maska dłoni, tło → jednolity kolor          segment.py: segment()
  ▼
obraz szary
  │  [--preprocess] CLAHE / equalize / gamma / filtr          preprocess.py: build_pipeline()
  ▼
resize 28×28 (INTER_AREA) → wektor 784, wartości [0,1]       camera.py: _crop_to_feature()
  │
  ▼
klasyfikator → litera                                         predict.py: predict_sign()
  │  [--debug] panele: maska + Grad-CAM                       overlay.py, gradcam.py
  ▼
okno OpenCV
```

Kolejność jest celowa: **najpierw segmentacja** (działa na kolorze, potrzebuje BGR),
**potem preprocessing** (działa na szarości), **na końcu zmniejszenie** do 28×28
(filtry na większym obrazie działają dokładniej).

---

## 3. Preprocessing — `src/vision/preprocess.py`

**Dlaczego:** model działa na surowych pikselach, więc zmiana jasności o 30%
zmienia *każdą* cechę wejściową. Normalizacja kontrastu i jasności usuwa tę
zmienność, zanim obraz trafi do modelu.

**Dostępne kroki** (słownik `PREPROCESSORS`, łączone po przecinku, np. `clahe,median`):

| Krok | Funkcja | Jak działa |
|---|---|---|
| `clahe` | `apply_clahe` | **CLAHE** — wyrównanie histogramu *lokalnie* w kafelkach 4×4 z limitem kontrastu (clip=2). Lokalnie, bo cień pada na część dłoni; limit, żeby nie wzmacniać szumu na płaskich obszarach. Kafelki łączone interpolacją dwuliniową. |
| `equalize` | `equalize_hist` | Globalne wyrównanie histogramu — dystrybuanta jasności rozciągnięta na pełny zakres 0–255. Prostsze, gorsze przy nierównym świetle (punkt odniesienia do porównań). |
| `gamma` | `auto_gamma` | Korekcja gamma `out = in^γ` przez tablicę LUT. γ dobierana automatycznie: `γ = ln(0.5) / ln(średnia)`, czyli średnia jasność trafia w środek skali. Rozjaśnia za ciemne i przyciemnia prześwietlone. |
| `gaussian` | `denoise(..., "gaussian")` | Filtr Gaussa 3×3 — splot z jądrem gaussowskim, tłumi szum gaussowski matrycy. |
| `median` | `denoise(..., "median")` | Filtr medianowy 3×3 — nieliniowy, usuwa szum typu „sól i pieprz” i zachowuje krawędzie lepiej niż Gauss. |

**W kodzie:**
- każdy krok to czysta funkcja `uint8 (H,W) → uint8 (H,W)`; `build_pipeline(names)`
  składa je w jedną funkcję (wzorzec kompozycji), nieznana nazwa → `ValueError`;
- `apply_to_vectors(X, pipeline)` przepuszcza przez ten sam pipeline cały zbiór
  treningowy (wektory 784 → obraz 28×28 → kroki → wektor);
- **spójność trening/inferencja:** `train --preprocess clahe` zapisuje obok modelu
  plik `<model>.preprocess.json` (`save_steps`). `eval`, `bench` i `infer` czytają
  go (`load_steps`), więc model zawsze dostaje obrazy przetworzone tak jak przy
  treningu — bez pilnowania flag ręcznie.

---

## 4. Segmentacja dłoni — `src/vision/segment.py`

**Dlaczego:** w danych treningowych tło jest jednolite. Na kamerze tło jest
dowolne, a po zmniejszeniu do 28×28 jego krawędzie i plamy wyglądają dla modelu
jak fragmenty dłoni. Usuwamy tło i zastępujemy je **jednolitym kolorem
kontrastującym z dłonią**, żeby wejście przypominało dane treningowe: w MNIST
tło jest jednolite, ale zawsze ma inny odcień niż dłoń, więc widać jej sylwetkę.

**Metody** (`--segment`):

| Metoda | Funkcja | Jak działa | Wady |
|---|---|---|---|
| `ycrcb` | `skin_mask_ycrcb` | Progowanie koloru skóry w przestrzeni **YCrCb**: 133 ≤ Cr ≤ 173, 77 ≤ Cb ≤ 127. Y (jasność) jest pomijane, więc próg mniej zależy od oświetlenia niż w RGB. | twarz, drewno, beżowe tło też są „skórą” |
| `hsv` | `skin_mask_hsv` | Progowanie w **HSV**: odcień H 0–25 (czerwono-pomarańczowy), umiarkowane nasycenie, minimalna jasność. | wrażliwsze na barwę światła |
| `otsu` | `otsu_mask` | **Metoda Otsu** — automatyczny próg jasności maksymalizujący wariancję międzyklasową (dłoń vs tło). Za pierwszy plan uznajemy klasę w środku wycinka (bbox jest wycentrowany na dłoni). | działa tylko przy kontraście dłoń/tło |
| `hull` | `landmark_hull_mask` | **Otoczka wypukła** 21 punktów MediaPipe (`convexHull` + `fillConvexPoly`), poszerzona **dylatacją** (punkty leżą na stawach, więc bez dylatacji obcięłoby czubki palców). | obejmuje też przestrzeń między palcami |
| `hull+ycrcb` | `segment` | **Połączenie**: otoczka ogranicza obszar, w którym może być dłoń, a kolor skóry wewnątrz niej daje dokładny kontur. Jeśli kolor skóry zawiedzie (<20% otoczki), wracamy do samej otoczki. | — (zalecana) |

**Oczyszczanie maski** — `refine_mask` (morfologia matematyczna):
1. **otwarcie** (erozja → dylatacja): usuwa drobne plamki „skóry” w tle;
2. **domknięcie** (dylatacja → erozja): zalepia dziury od cieni na dłoni;
3. **największa składowa spójna** (`connectedComponentsWithStats`): odrzuca inne
   obszary skóry, np. twarz w rogu kadru.

**Wypełnienie tła** — `apply_mask(fill="contrast", feather=...)`:
- wartość tła = średnia jasność dłoni **− 90** dla jasnej dłoni (≥ 110) albo
  **+ 90** dla ciemnej — między dłonią a tłem zawsze jest wyraźny skok jasności,
  czyli kontur, z którego model rozpoznaje kształt;
- **miękka krawędź**: maska rozmyta filtrem Gaussa służy jako współczynnik alfa
  (`out = α·dłoń + (1−α)·tło`), więc na granicy nie powstaje sztuczna, ostra
  linia, na której model mógłby się skupić.

> **Lekcja z testów na kamerze.** Pierwsza wersja wypełniała tło *średnią
> jasnością dłoni*. Maska była poprawna, ale dłoń zlewała się z tłem, znikała
> sylwetka, a Grad-CAM świecił na krawędziach wycinka zamiast na palcach — CNN
> mylił litery. Zmiana na tło kontrastowe naprawia przyczynę; to dobry przykład,
> jak Grad-CAM pomógł znaleźć błąd w przetwarzaniu obrazu.

**W kodzie:** `CameraSource` (`src/inference/camera.py`) przelicza punkty MediaPipe
z układu klatki do układu wycinka (`lm.x * w - x1`) i wywołuje `segment()` w
`_crop_to_feature`. Maska 28×28 jest dostępna jako `source.last_mask` (panel
debug). Segmentacji **nie** stosujemy do zbioru CSV — tam tło już jest jednolite.

---

## 5. Grad-CAM — `src/vision/gradcam.py`

**Dlaczego:** CNN to „czarna skrzynka”. Grad-CAM pokazuje, które piksele wejścia
najbardziej przemawiały za wybraną literą — widać, czy sieć patrzy na palce, czy
np. na krawędź tła (wtedy wiadomo, że trzeba poprawić segmentację).

**Jak działa** (`gradcam()`):
1. Bierzemy ostatnią warstwę splotową (`Conv2D`) — ma jeszcze informację
   przestrzenną, a już wysokopoziomowe cechy.
2. Liczymy gradient wyniku klasy *c* względem map cech `A_k` tej warstwy
   (`tf.GradientTape`).
3. Waga mapy: `α_k = średnia gradientu po pikselach` (ile mapa *k* „pomaga” klasie *c*).
4. Mapa ciepła: `ReLU(Σ α_k · A_k)` — ReLU zostawia tylko dowody *za* klasą.
5. Normalizacja do [0,1], powiększenie do 28×28, nałożenie kolorem `COLORMAP_JET`
   na obraz (`overlay_heatmap`): czerwone = ważne, niebieskie = nieistotne.

**W kodzie:** `CnnPredictor` (`src/model/classifiers/cnn.py`) udostępnia
`keras_model` i `labels`; `explain()` zwraca mapę + top-3 klasy z
prawdopodobieństwami; `supports_gradcam()` sprawdza, czy model to CNN
(dla SVC/RF Grad-CAM nie ma sensu — nie mają warstw splotowych ani gradientów).

**Użycie:**
- `infer --source camera ... -d` → dodatkowe panele w oknie: *mask*, *grad-cam*;
- `infer --source csv --row 42 ... -d` → `artifacts/debug/row_42_gradcam.png` +
  top-3 w konsoli;
- w oknie kamery z `-d` i CNN pod literą widać top-3 z prawdopodobieństwami
  (np. `W 34% | V 21% | K 9%` — niska pewność = model zgaduje);
- klawisz **S** (zawsze, także bez `-d`) zapisuje do `artifacts/debug/` klatkę,
  okno, *model input*, maskę i Grad-CAM — `src/inference/debug.py: save_snapshot`.

---

## 6. Benchmark odporności — `src/vision/bench.py`

**Dlaczego:** żeby pokazać *liczbami*, że preprocessing coś daje, a nie tylko
„wygląda lepiej”.

**Jak działa:** na zbiorze testowym sztucznie psujemy obrazy (`perturb` w
`preprocess.py`) — przyciemnienie, spadek kontrastu, szum gaussowski, rozmycie —
w sile 0 / 0,25 / 0,5 / 0,75. Po zepsuciu przepuszczamy obraz przez pipeline
preprocessingu modelu (tak jak zepsuta klatka z kamery przeszłaby przez
pipeline) i liczymy dokładność. Wynik: tabela w konsoli + `artifacts/bench_<model>.csv`
(do wykresu w sprawozdaniu).

**Eksperyment do sprawozdania:**
```bash
uv run python main.py train --classifier cnn --model artifacts/cnn_raw.keras
uv run python main.py train --classifier cnn --model artifacts/cnn_clahe.keras --preprocess clahe
uv run python main.py bench --model artifacts/cnn_raw.keras
uv run python main.py bench --model artifacts/cnn_clahe.keras
```
Oczekiwanie: przy `brightness` i `contrast` model z CLAHE/gamma traci mniej
dokładności; przy `noise` pomaga `median`/`gaussian`.

---

## 7. Zmiany w istniejącym kodzie

| Plik | Zmiana |
|---|---|
| `src/inference/camera.py` | `CameraSource(preprocess=..., segmentation=...)` — opcjonalne, domyślnie stare zachowanie; `_crop_to_feature` robi segmentację + preprocessing; nowa właściwość `last_mask` |
| `src/model/classifiers/cnn.py` | właściwości `keras_model`, `labels` (dla Grad-CAM) |
| `src/inference/overlay.py` | **nowy** — rysowanie przeniesione z `main.py` (`main.py` ma być cienki); `draw_panels` rysuje rząd miniatur |
| `src/inference/debug.py` | **nowy** — zapis zrzutów diagnostycznych (klawisz S), formatowanie top-3 |
| `main.py` | tryb `bench`, flagi `--preprocess`, `--segment`, `-d/--debug`, klawisz S — tylko okablowanie |
| `tests/vision/` | testy dla każdego modułu (przypadek poprawny + błędny), syntetyczne obrazy w `tests/conftest.py` |

Nowych zależności brak — wszystko na `opencv-python`, `numpy`, `tensorflow`.

---

## 8. Ograniczenia (warto powiedzieć samemu, zanim zapyta prowadzący)

- Progi skóry YCrCb/HSV są z literatury — przy innym świetle/karnacji mogą
  wymagać strojenia; stąd wariant `hull+ycrcb` z bezpiecznym powrotem do otoczki.
- Segmentację oceniamy jakościowo (panel maski), bo zbiór MNIST nie ma masek
  ani zdjęć z tłem — nie da się policzyć IoU na prawdziwych danych.
- Benchmark używa *syntetycznych* zakłóceń — to przybliżenie warunków z kamery.
- Grad-CAM tylko dla CNN; dla SVC/RF potrzebne byłyby inne metody (np. *occlusion*).

## 9. Typowe pytania

- **Dlaczego CLAHE, a nie zwykłe wyrównanie histogramu?** Globalne wyrównanie
  liczy jeden histogram dla całego obrazu — cień na pół dłoni zostaje. CLAHE
  wyrównuje lokalnie, a limit kontrastu nie wzmacnia szumu.
- **Dlaczego YCrCb do skóry?** Oddziela jasność (Y) od barwy (Cr, Cb); kolor
  skóry różnych osób skupia się w wąskim zakresie Cr/Cb niezależnie od oświetlenia.
- **Po co morfologia?** Maska z progowania ma szum (plamki w tle, dziury na
  dłoni); otwarcie usuwa plamki, domknięcie zalepia dziury.
- **Po co zapisywać kroki preprocessingu przy modelu?** Model trenowany na
  obrazach po CLAHE, dostając surowe obrazy, widzi inny rozkład danych i traci
  dokładność — plik `.preprocess.json` to wyklucza.
- **Dlaczego tło ma kontrastować z dłonią, a nie być np. jej średnią
  jasnością?** W obrazie 28×28 najważniejsza jest sylwetka dłoni. Tło w tym
  samym odcieniu co dłoń ją usuwa (sprawdziliśmy to na kamerze — model się
  mylił, Grad-CAM patrzył na krawędzie). Stała przesunięta o ±90 od jasności
  dłoni daje kontur jak w MNIST, a nie zależy od koloru oryginalnego tła.
- **Po co rozmywać krawędź maski?** Ostra krawędź maski to sztuczny kontur,
  którego nie ma w danych treningowych; rozmycie (alpha blending) daje
  naturalne przejście jak na zdjęciu.
- **Co znaczy czerwony obszar w Grad-CAM?** Piksele, których zwiększenie
  najbardziej podniosłoby wynik przewidzianej klasy w ostatniej warstwie splotowej.
