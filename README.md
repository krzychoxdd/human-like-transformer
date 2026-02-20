# 🧠 Constrained Transformer

**Transformer z ludzkimi wadami** — eksperymentalny model AI z celowymi ograniczeniami inspirowanymi ludzkim mózgiem.

## Idea

Cała branża AI zmierza w jednym kierunku: większe modele, więcej parametrów, więcej pamięci, więcej mocy obliczeniowej. Ten projekt idzie pod prąd i zadaje pytanie:

> **Co się stanie jeśli damy modelowi ludzkie ograniczenia? Czy wymuszą one sprytniejsze zachowania?**

Ewolucja biologiczna pokazuje, że ograniczenia wymuszają innowację. Ludzki mózg jest energetycznie drogi (2% masy ciała, 20% energii), ma ograniczoną pamięć roboczą (~7 elementów) i nie może "myśleć w nieskończoność" — a mimo to radzi sobie lepiej niż systemy o wielokrotnie większych zasobach.

Ten projekt implementuje 5 "wad" w architekturze Transformer i bada czy wymuszają one ciekawe strategie.

## 5 zaimplementowanych ograniczeń

### 1. 🗃️ Ograniczona pamięć (Memory Gate)

Standardowy transformer widzi cały kontekst jednakowo. Nasz model ma **budżet pamięci** — może pamiętać tylko N tokenów z przeszłości. Sam wybiera które zapamiętać, a reszta jest bezpowrotnie kasowana.

Uczony moduł `MemoryGate` ocenia "ważność" każdego tokenu i przepuszcza tylko najważniejsze.

**Analogia:** Czytasz długi tekst, ale pamiętasz tylko kluczowe punkty. Mózg automatycznie filtruje co jest warte zapamiętania.

### 2. 🔄 Recykling myślenia (Thinking Controller)

Zamiast stałej głębokości (np. 12 warstw), model ma tylko 2–4 warstwy które może **zapętlić**. Sam decyduje ile razy przepuścić myśl przez te same warstwy — w zależności od trudności pytania.

Mechanizm oparty na Adaptive Computation Time (Graves, 2016) z learned halting probability.

**Analogia:** Proste pytanie ("ile to 2+2?") — myślisz sekundę. Trudne pytanie — myślisz dłużej. Ale masz limit — nie możesz myśleć w nieskończoność.

### 3. 👁️ Budżet uwagi (Budgeted Attention)

Standardowy attention patrzy na wszystkie tokeny jednakowo (O(n²)). Nasz attention ma budżet — może "uważnie patrzeć" tylko na frakcję tokenów. Na resztę jedynie "zerka" z mniejszą precyzją.

Osobna sieć `attention_router` decyduje GDZIE patrzeć uważnie, zanim jeszcze zacznie się właściwe attention.

**Analogia:** Czytasz stronę tekstu — nie czytasz każdego słowa z taką samą uwagą. Skanujesz, a potem skupiasz się na ważnych fragmentach.

### 4. 🎯 Niepewność (Confidence Head)

Osobna głowa sieci która przy każdym tokenie mówi: "jak bardzo jestem pewny tej odpowiedzi?" (wartość 0–1).

Podczas treningu model jest **karany za wysoką pewność przy błędnych odpowiedziach**. Uczy się kalibrować swoją pewność — mówić "nie wiem" gdy nie wie.

**Analogia:** Ludzie też mają poczucie pewności. Różnica — model jest explicite karany za złą kalibrację, więc (teoretycznie) uczy się tego lepiej.

### 5. 🧹 Zapominanie (Selective Weight Decay)

Wagi które są bliskie zeru są przesuwane jeszcze bliżej zera po każdym kroku treningowym. Silne połączenia zostają, słabe zanikają.

To **nie** jest standardowy weight decay (który zmniejsza wszystkie wagi jednakowo). To selektywne zapominanie — nieużywane ścieżki neuronowe słabną jak w prawdziwym mózgu.

**Analogia:** Synapsy które nie są wzmacniane — zanikają. Use it or lose it.

## Architektura

```
Wejście (tokeny)
    │
    ▼
┌─────────────┐
│  Embedding   │  token → wektor
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ Memory Gate  │  ← WADA 1: wybierz co zapamiętać (reszta = kasowana)
│ (top-K)      │
└──────┬──────┘
       │
       ▼
┌──────────────────────────────────────┐
│  Thinking Controller (recykling)     │  ← WADA 2: zapętlaj warstwy
│  ┌────────────────────────────────┐  │
│  │ Transformer Block              │  │
│  │  ├─ Budgeted Attention ────────│──│── WADA 3: budżet uwagi
│  │  ├─ LayerNorm                  │  │
│  │  └─ FeedForward                │  │
│  └──────────┬─────────────────────┘  │
│             │ ◄── zapętlaj? ─────────│── model sam decyduje
│             │     (max N razy)       │
└──────────────────────┬───────────────┘
                       │
                       ▼
              ┌────────┴────────┐
              │                 │
              ▼                 ▼
      ┌──────────────┐  ┌──────────────┐
      │   LM Head     │  │  Confidence   │  ← WADA 4: "jak pewny jestem?"
      │  (następne     │  │    Head       │
      │   słowo)       │  │   (0–1)       │
      └──────────────┘  └──────────────┘

+ WADA 5: Zapominanie (po każdym batchu słabe wagi → zanikają)
```

## Szybki start

### Wymagania

```bash
pip install torch matplotlib numpy
```

- Python 3.10+
- PyTorch 2.0+
- GPU opcjonalne (działa na CPU, ale wolniej)

### Trenuj model

```bash
python constrained_transformer.py
```

Model wytrenuje się na wbudowanym zbiorze danych, uruchomi testy automatyczne i otworzy interaktywny chat.

### Uruchom benchmark (porównanie z modelem standardowym)

```bash
python benchmark.py
```

Benchmark automatycznie:
1. Trenuje dwa modele na tych samych danych (constrained vs standard)
2. Uruchamia 4 kategorie testów (znane, warianty, nowe, długi kontekst)
3. Testuje każdą "wadę" osobno
4. Generuje wykresy PNG i raport Markdown

Wyniki trafiają do folderu `benchmark_results/`.

## Konfiguracja "wad"

Wszystkie ograniczenia ustawiasz w jednym miejscu:

```python
config = ConstrainedConfig(
    # Rozmiar modelu
    d_model=128,          # Wymiar wewnętrzny
    n_heads=4,            # Głowy uwagi
    d_ff=256,             # Feedforward

    # --- WADY ---
    memory_slots=16,      # Ile tokenów pamięta (↓ = trudniej)
    n_layers=2,           # Ile warstw (↓ = głupszy)
    max_recycles=4,       # Max zapętleń (↑ = dłużej myśli)
    attention_budget=0.5, # % tokenów z pełną uwagą (↓ = bardziej selektywny)
    confidence_penalty_weight=0.3,  # Kara za fałszywą pewność
    weight_decay_rate=0.001,        # Szybkość zapominania
)
```

Eksperymentuj z wartościami. Kluczowe pytania:

- Co się stanie gdy `memory_slots=4`? (ekstremalnie mała pamięć)
- Co gdy `max_recycles=1`? (zero recyklingu — płytkie myślenie)
- Co gdy `attention_budget=0.1`? (model widzi uważnie tylko 10% tokenów)

## Struktura projektu

```
├── constrained_transformer.py   # Model + trening + chat
├── benchmark.py                 # Porównanie z modelem standardowym
├── benchmark_results/           # (generowane automatycznie)
│   ├── REPORT.md                # Raport z wynikami
│   ├── 01_training_loss.png     # Krzywa uczenia
│   ├── 02_thinking_depth.png    # Głębokość myślenia w czasie
│   ├── 03_keyword_hits.png      # Trafność odpowiedzi
│   └── 04_coherence.png         # Spójność odpowiedzi
└── model/                       # (generowane po treningu)
    ├── model.pt                 # Wagi modelu
    ├── tokenizer.json           # Słownik
    └── config.json              # Konfiguracja
```

## Kontekst naukowy

Ten projekt łączy kilka istniejących koncepcji w nową całość:

| Mechanizm | Inspiracja |
|-----------|-----------|
| Memory Gate | Compressive Transformer (Rae et al., 2019) |
| Recykling myślenia | Adaptive Computation Time (Graves, 2016), Universal Transformer (Dehghani et al., 2018) |
| Budżet uwagi | Sparse Transformers (Child et al., 2019), Routing Transformer (Roy et al., 2021) |
| Głowa niepewności | Bayesian Deep Learning, calibration research |
| Zapominanie | Neuroplastyczność, synaptic pruning |

Nowość polega na **połączeniu wszystkich pięciu ograniczeń w jednym modelu** i badaniu ich interakcji.

## Pytania badawcze

1. Czy model z ograniczeniami osiąga porównywalną jakość do standardowego przy mniejszych zasobach?
2. Czy model adaptuje głębokość myślenia do trudności pytania? (więcej recykli = trudniejsze pytanie)
3. Czy głowa niepewności jest dobrze skalibrowana? (niska pewność na nieznanych pytaniach)
4. Czy ograniczona pamięć wymusza lepszą hierarchizację informacji?
5. Czy selektywne zapominanie prowadzi do bardziej "wydajnych" wag?

## Ograniczenia

To jest proof-of-concept, nie produkcyjny model:

- Mały zbiór treningowy (~30 unikalnych zdań) — model nie będzie odpowiadał sensownie na nieznane pytania
- Prosty tokenizer na poziomie słów (prawdziwe modele używają BPE/SentencePiece)
- Nie testowano na dużej skali — wyniki mogą wyglądać inaczej przy milionach parametrów

Żeby wyniki były bardziej wiarygodne, potrzebujesz: większego datasetu (np. z Hugging Face), większego modelu (512+ d_model), i dłuższego treningu.

## Licencja

MIT — rób z tym co chcesz.
