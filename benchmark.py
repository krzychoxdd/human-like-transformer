"""
=============================================================================
BENCHMARK & ANALIZA — Constrained vs Standard Transformer
=============================================================================

Moduł do testowania i porównywania modelu z "wadami" vs standardowego.
Generuje wyniki, wykresy i raport gotowy do wrzucenia na GitHuba.

Wymagania: pip install torch matplotlib numpy pandas seaborn
Użycie: python benchmark.py

Skrypt automatycznie:
1. Trenuje oba modele (constrained + standard) na tych samych danych
2. Porównuje je na baterii testów
3. Generuje wykresy i raport w markdown
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import json
import os
import time
import random
from dataclasses import dataclass, field
from typing import Optional, Tuple
from collections import defaultdict

# Spróbuj zaimportować biblioteki do wykresów
try:
    import matplotlib
    matplotlib.use('Agg')  # Bez wyświetlania okien
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("[!] Brak matplotlib — wykresy nie będą generowane")
    print("    pip install matplotlib")

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    import math as np_fallback
    HAS_NUMPY = False

# Import modelu z głównego pliku
from constrained_transformer import (
    ConstrainedConfig,
    ConstrainedTransformer,
    SimpleTokenizer,
    constrained_loss,
    apply_forgetting,
    generate,
    create_training_data,
)


# =============================================================================
# STANDARDOWY TRANSFORMER (do porównania)
# =============================================================================
# Bez żadnych "wad" — klasyczna architektura, te same rozmiary

class StandardTransformerBlock(nn.Module):
    """Zwykły blok transformera — bez budżetu uwagi, bez ograniczeń."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        batch_size, seq_len, d_model = x.shape

        # Standard multi-head attention
        residual = x
        x = self.norm1(x)

        Q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Causal mask
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device))
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0) == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        x = residual + self.W_o(out)

        # Feedforward
        x = x + self.ff(self.norm2(x))
        return x


class StandardTransformer(nn.Module):
    """
    Standardowy transformer BEZ ograniczeń.
    Te same rozmiary co constrained — żeby porównanie było fair.

    Różnice:
    - Pełna pamięć (widzi cały kontekst)
    - Stała głębokość (bez recyklingu)
    - Pełny attention (bez budżetu)
    - Bez głowy niepewności
    - Bez zapominania
    """

    def __init__(self, config: ConstrainedConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)

        # Tyle samo warstw co constrained ma ŁĄCZNIE (layers × max_recycles)
        # żeby porównanie mocy obliczeniowej było fair
        total_depth = config.n_layers * config.max_recycles
        self.layers = nn.ModuleList([
            StandardTransformerBlock(config.d_model, config.n_heads, config.d_ff)
            for _ in range(total_depth)
        ])

        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        total_params = sum(p.numel() for p in self.parameters())
        print(f"[Standard Model] {total_params:,} parametrów | {total_depth} warstw")

    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        return logits


# =============================================================================
# ZBIÓR TESTOWY
# =============================================================================

def create_test_data():
    """
    Testy podzielone na kategorie:
    1. ZNANE    — dokładnie te same wzorce co w treningu
    2. PODOBNE  — lekkie wariacje znanych wzorców
    3. NOWE     — pytania których model nigdy nie widział
    4. DŁUGIE   — dłuższe konteksty (test pamięci)

    Każdy test ma: prompt, oczekiwana odpowiedź (lub słowa kluczowe),
    kategoria, trudność
    """
    tests = {
        "znane": [
            # Model to widział podczas treningu — powinien znać
            {"prompt": "pytanie co to jest pies",
             "keywords": ["zwierzę", "domowe"],
             "difficulty": "łatwe"},
            {"prompt": "pytanie jaki kolor ma niebo",
             "keywords": ["niebieskie"],
             "difficulty": "łatwe"},
            {"prompt": "pytanie co robi kot",
             "keywords": ["miauczy", "śpi"],
             "difficulty": "łatwe"},
            {"prompt": "pytanie ile nóg ma pająk",
             "keywords": ["osiem"],
             "difficulty": "łatwe"},
            {"prompt": "pytanie co jest gorące",
             "keywords": ["ogień", "gorący"],
             "difficulty": "łatwe"},
            {"prompt": "pytanie co to jest słońce",
             "keywords": ["gwiazda"],
             "difficulty": "łatwe"},
        ],
        "podobne": [
            # Warianty — model musi uogólnić
            {"prompt": "pytanie czym jest pies",
             "keywords": ["zwierzę"],
             "difficulty": "średnie"},
            {"prompt": "pytanie co robi pies",
             "keywords": ["szczeka", "biega"],
             "difficulty": "średnie"},
            {"prompt": "pytanie jaki kolor ma trawa",
             "keywords": ["zielona"],
             "difficulty": "średnie"},
            {"prompt": "pytanie gdzie żyje ryba",
             "keywords": ["woda", "morze"],
             "difficulty": "średnie"},
        ],
        "nowe": [
            # Zupełnie nowe — model NIGDY tego nie widział
            # Tu testujemy jak model radzi sobie z nieznanym
            # i czy głowa niepewności poprawnie raportuje niską pewność
            {"prompt": "pytanie co to jest komputer",
             "keywords": [],  # Nie oczekujemy poprawnej odpowiedzi
             "difficulty": "trudne"},
            {"prompt": "pytanie kto wynalazł telefon",
             "keywords": [],
             "difficulty": "trudne"},
            {"prompt": "pytanie ile planet jest w układzie słonecznym",
             "keywords": [],
             "difficulty": "trudne"},
            {"prompt": "pytanie co to jest grawitacja",
             "keywords": [],
             "difficulty": "trudne"},
        ],
        "długie": [
            # Dłuższe prompty — test pamięci
            # Constrained model musi wybrać co zapamiętać
            {"prompt": "pytanie kot to zwierzę które miauczy i śpi a pies to zwierzę które szczeka i biega więc co robi kot",
             "keywords": ["miauczy", "śpi"],
             "difficulty": "trudne"},
            {"prompt": "pytanie niebo jest niebieskie trawa jest zielona ogień jest gorący lód jest zimny jaki kolor ma niebo",
             "keywords": ["niebieskie"],
             "difficulty": "trudne"},
        ],
    }

    return tests


# =============================================================================
# METRYKI
# =============================================================================

class Metrics:
    """Zbiera i oblicza metryki porównawcze."""

    def __init__(self):
        self.results = defaultdict(list)

    def keyword_hit_rate(self, response: str, keywords: list[str]) -> float:
        """
        Jaki procent oczekiwanych słów kluczowych pojawił się w odpowiedzi?
        1.0 = wszystkie, 0.0 = żadne
        """
        if not keywords:
            return 0.0  # Brak oczekiwanych keywords (test nowych pytań)

        response_lower = response.lower()
        hits = sum(1 for kw in keywords if kw.lower() in response_lower)
        return hits / len(keywords)

    def perplexity_from_loss(self, loss: float) -> float:
        """
        Perplexity = e^loss
        Im niższe — tym lepiej model przewiduje następne słowo.
        Ludzkie rozumienie: "ile słów model rozważa na każdym kroku"
        Perplexity 10 = model wybiera z ~10 opcji
        Perplexity 1000 = model jest zagubiony
        """
        return math.exp(min(loss, 20))  # Cap żeby nie wybuchło

    def response_coherence(self, response: str) -> float:
        """
        Prosta miara spójności: ile słów w odpowiedzi to unikalne słowa
        vs powtórzenia. Dużo powtórzeń = model "zapętlił się".

        0.0 = same powtórzenia (źle)
        1.0 = same unikalne słowa (dobrze, ale podejrzane)
        ~0.5-0.8 = normalny język
        """
        words = response.lower().split()
        if len(words) == 0:
            return 0.0
        unique = len(set(words))
        return unique / len(words)

    def response_length(self, response: str) -> int:
        """Ile słów w odpowiedzi."""
        return len(response.split())


# =============================================================================
# TRENING OBU MODELI
# =============================================================================

def train_both_models(config: ConstrainedConfig, texts: list[str], tokenizer: SimpleTokenizer):
    """
    Trenuje oba modele na tych samych danych, z tą samą konfiguracją.
    Zbiera historię loss per epoka do wykresu.
    """
    encoded = [tokenizer.encode(t) for t in texts]

    # === MODEL 1: CONSTRAINED (z wadami) ===
    print("\n" + "=" * 60)
    print("Trenuję: CONSTRAINED TRANSFORMER (z wadami)")
    print("=" * 60)

    constrained_model = ConstrainedTransformer(config).to(config.device)
    c_optimizer = torch.optim.AdamW(constrained_model.parameters(), lr=config.learning_rate)
    c_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(c_optimizer, config.num_epochs)
    c_loss_history = []
    c_recycle_history = []

    start_time = time.time()

    for epoch in range(config.num_epochs):
        constrained_model.train()
        total_loss = 0
        total_recycles = 0
        num_batches = 0
        random.shuffle(encoded)

        for i in range(0, len(encoded), config.batch_size):
            batch = encoded[i:i + config.batch_size]
            max_len = min(max(len(s) for s in batch), config.max_seq_len)
            padded = [s[:max_len] + [0] * (max_len - len(s[:max_len])) for s in batch]

            input_ids = torch.tensor(padded, dtype=torch.long, device=config.device)
            x, y = input_ids[:, :-1], input_ids[:, 1:]

            logits, confidence, recycles = constrained_model(x)
            min_len = min(logits.shape[1], y.shape[1])
            loss = constrained_loss(logits[:, :min_len], y[:, :min_len], confidence[:, :min_len], config.confidence_penalty_weight)

            c_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(constrained_model.parameters(), 1.0)
            c_optimizer.step()
            apply_forgetting(constrained_model, config.weight_decay_rate)

            total_loss += loss.item()
            total_recycles += recycles
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        avg_recycles = total_recycles / max(num_batches, 1)
        c_loss_history.append(avg_loss)
        c_recycle_history.append(avg_recycles)
        c_scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoka {epoch+1:3d} | Loss: {avg_loss:.4f} | Recykle: {avg_recycles:.1f}")

    c_time = time.time() - start_time
    print(f"  Czas treningu: {c_time:.1f}s")

    # === MODEL 2: STANDARD (bez wad) ===
    print("\n" + "=" * 60)
    print("Trenuję: STANDARD TRANSFORMER (bez wad)")
    print("=" * 60)

    standard_model = StandardTransformer(config).to(config.device)
    s_optimizer = torch.optim.AdamW(standard_model.parameters(), lr=config.learning_rate)
    s_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(s_optimizer, config.num_epochs)
    s_loss_history = []

    start_time = time.time()

    for epoch in range(config.num_epochs):
        standard_model.train()
        total_loss = 0
        num_batches = 0
        random.shuffle(encoded)

        for i in range(0, len(encoded), config.batch_size):
            batch = encoded[i:i + config.batch_size]
            max_len = min(max(len(s) for s in batch), config.max_seq_len)
            padded = [s[:max_len] + [0] * (max_len - len(s[:max_len])) for s in batch]

            input_ids = torch.tensor(padded, dtype=torch.long, device=config.device)
            x, y = input_ids[:, :-1], input_ids[:, 1:]

            logits = standard_model(x)
            min_len = min(logits.shape[1], y.shape[1])
            loss = F.cross_entropy(logits[:, :min_len].reshape(-1, config.vocab_size), y[:, :min_len].reshape(-1), ignore_index=0)

            s_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(standard_model.parameters(), 1.0)
            s_optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        s_loss_history.append(avg_loss)
        s_scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoka {epoch+1:3d} | Loss: {avg_loss:.4f}")

    s_time = time.time() - start_time
    print(f"  Czas treningu: {s_time:.1f}s")

    return {
        "constrained": {
            "model": constrained_model,
            "loss_history": c_loss_history,
            "recycle_history": c_recycle_history,
            "train_time": c_time,
            "params": sum(p.numel() for p in constrained_model.parameters()),
        },
        "standard": {
            "model": standard_model,
            "loss_history": s_loss_history,
            "recycle_history": None,
            "train_time": s_time,
            "params": sum(p.numel() for p in standard_model.parameters()),
        },
    }


# =============================================================================
# GENEROWANIE DLA STANDARD MODELU
# =============================================================================

@torch.no_grad()
def generate_standard(
    model: StandardTransformer,
    tokenizer: SimpleTokenizer,
    prompt: str,
    max_new_tokens: int = 30,
    temperature: float = 0.8
) -> str:
    """Generuje odpowiedź ze standardowego modelu."""
    model.eval()
    device = model.config.device

    input_ids = tokenizer.encode(prompt)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        current = input_tensor[:, -model.config.max_seq_len:]
        logits = model(current)
        next_logits = logits[:, -1, :] / temperature
        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, 1)

        if next_token.item() == tokenizer.word_to_id.get("<EOS>", 3):
            break

        input_tensor = torch.cat([input_tensor, next_token], dim=1)

    generated = input_tensor[0].tolist()[len(input_ids):]
    return tokenizer.decode(generated)


# =============================================================================
# URUCHOMIENIE TESTÓW
# =============================================================================

def run_tests(results: dict, tokenizer: SimpleTokenizer):
    """
    Uruchamia baterię testów na obu modelach.
    Zwraca szczegółowe wyniki per test.
    """
    tests = create_test_data()
    metrics = Metrics()

    all_results = {
        "constrained": defaultdict(list),
        "standard": defaultdict(list),
    }

    print("\n" + "=" * 60)
    print("URUCHAMIAM TESTY")
    print("=" * 60)

    c_model = results["constrained"]["model"]
    s_model = results["standard"]["model"]

    for category, test_list in tests.items():
        print(f"\n--- Kategoria: {category.upper()} ---")

        for test in test_list:
            prompt = test["prompt"]
            keywords = test["keywords"]

            # Constrained model
            c_response, c_confidence, c_recycles = generate(c_model, tokenizer, prompt)
            c_keyword_hit = metrics.keyword_hit_rate(c_response, keywords)
            c_coherence = metrics.response_coherence(c_response)

            # Standard model
            s_response = generate_standard(s_model, tokenizer, prompt)
            s_keyword_hit = metrics.keyword_hit_rate(s_response, keywords)
            s_coherence = metrics.response_coherence(s_response)

            # Zbierz wyniki
            all_results["constrained"][category].append({
                "prompt": prompt,
                "response": c_response,
                "keyword_hit": c_keyword_hit,
                "coherence": c_coherence,
                "confidence": c_confidence,
                "recycles": c_recycles,
                "difficulty": test["difficulty"],
            })

            all_results["standard"][category].append({
                "prompt": prompt,
                "response": s_response,
                "keyword_hit": s_keyword_hit,
                "coherence": s_coherence,
                "confidence": None,  # Standard model nie ma głowy pewności
                "recycles": None,
                "difficulty": test["difficulty"],
            })

            # Wypisz porównanie
            print(f"\n  Prompt: {prompt}")
            print(f"  Constrained: {c_response[:80]}")
            print(f"    Hit: {c_keyword_hit:.0%} | Spójność: {c_coherence:.2f} | "
                  f"Pewność: {c_confidence:.1%} | Recykle: {c_recycles:.0f}")
            print(f"  Standard:    {s_response[:80]}")
            print(f"    Hit: {s_keyword_hit:.0%} | Spójność: {s_coherence:.2f}")

    return all_results


# =============================================================================
# SPECJALNE TESTY "WAD"
# =============================================================================

def test_memory_gate(results: dict, tokenizer: SimpleTokenizer):
    """
    Test specyficzny dla WADY 1: Ograniczona pamięć.

    Podajemy coraz dłuższe konteksty i sprawdzamy:
    - Czy model poprawnie wybiera co zapamiętać?
    - Jak jakość spada z długością kontekstu?
    - Co model "zapomina" a co "pamięta"?
    """
    print("\n" + "=" * 60)
    print("TEST SPECJALNY: Pamięć (co model zapomina?)")
    print("=" * 60)

    c_model = results["constrained"]["model"]
    memory_results = []

    prompts_by_length = [
        # Krótki (poniżej budżetu pamięci)
        ("pytanie co to jest pies", "krótki (5 tokenów)"),
        # Średni (blisko budżetu)
        ("pytanie pies to zwierzę domowe które szczeka i biega co to jest pies", "średni (~15 tokenów)"),
        # Długi (powyżej budżetu — model MUSI coś zapomnieć)
        ("pytanie kot miauczy pies szczeka ryba pływa ptak lata słoń jest duży mrówka jest mała "
         "ogień jest gorący lód jest zimny niebo jest niebieskie trawa jest zielona co to jest pies",
         "długi (~30 tokenów)"),
    ]

    for prompt, label in prompts_by_length:
        response, confidence, recycles = generate(c_model, tokenizer, prompt)
        print(f"\n  [{label}]")
        print(f"  Prompt: {prompt[:60]}...")
        print(f"  Odpowiedź: {response}")
        print(f"  Pewność: {confidence:.1%} | Recykle: {recycles:.0f}")

        memory_results.append({
            "label": label,
            "prompt_tokens": len(prompt.split()),
            "response": response,
            "confidence": confidence,
        })

    return memory_results


def test_thinking_depth(results: dict, tokenizer: SimpleTokenizer):
    """
    Test specyficzny dla WADY 2: Głębokość myślenia.

    Sprawdzamy: czy model używa więcej recykli na trudniejsze pytania?
    Jeśli tak — nauczył się "myśleć dłużej gdy jest trudniej".
    """
    print("\n" + "=" * 60)
    print("TEST SPECJALNY: Głębokość myślenia (recykling)")
    print("=" * 60)

    c_model = results["constrained"]["model"]
    thinking_results = []

    prompts_by_difficulty = [
        ("pytanie co to jest pies", "łatwe (znane)"),
        ("pytanie opisz kota", "średnie (wariant)"),
        ("pytanie co to jest grawitacja", "trudne (nowe)"),
        ("pytanie kot miauczy pies szczeka ryba pływa kto lata", "trudne (złożone)"),
    ]

    for prompt, label in prompts_by_difficulty:
        # Generuj kilka razy żeby zobaczyć średnią
        recycles_list = []
        confidences_list = []
        for _ in range(5):
            _, confidence, recycles = generate(c_model, tokenizer, prompt)
            recycles_list.append(recycles)
            confidences_list.append(confidence)

        avg_recycles = sum(recycles_list) / len(recycles_list)
        avg_confidence = sum(confidences_list) / len(confidences_list)

        print(f"\n  [{label}]")
        print(f"  Prompt: {prompt}")
        print(f"  Śr. recykli: {avg_recycles:.2f} | Śr. pewność: {avg_confidence:.1%}")

        thinking_results.append({
            "label": label,
            "avg_recycles": avg_recycles,
            "avg_confidence": avg_confidence,
        })

    return thinking_results


def test_confidence_calibration(results: dict, tokenizer: SimpleTokenizer):
    """
    Test specyficzny dla WADY 4: Kalibracja pewności.

    Kluczowe pytanie: czy model jest MNIEJ pewny na pytaniach
    których nie zna odpowiedzi?

    Dobra kalibracja: pewność ≈ faktyczna trafność
    Zła kalibracja: pewny na wszystkim albo niepewny na wszystkim
    """
    print("\n" + "=" * 60)
    print("TEST SPECJALNY: Kalibracja pewności")
    print("=" * 60)

    c_model = results["constrained"]["model"]
    calibration_results = []

    # Pytania z oczekiwanym poziomem pewności
    prompts = [
        ("pytanie co to jest pies", True, "Znane — powinien być pewny"),
        ("pytanie jaki kolor ma niebo", True, "Znane — powinien być pewny"),
        ("pytanie co to jest komputer", False, "Nowe — powinien być NIEpewny"),
        ("pytanie kto wynalazł telefon", False, "Nowe — powinien być NIEpewny"),
        ("pytanie ile planet jest w układzie", False, "Nowe — powinien być NIEpewny"),
    ]

    known_confidences = []
    unknown_confidences = []

    for prompt, is_known, label in prompts:
        # Kilka prób
        confs = []
        for _ in range(5):
            _, confidence, _ = generate(c_model, tokenizer, prompt)
            confs.append(confidence)

        avg_conf = sum(confs) / len(confs)

        if is_known:
            known_confidences.append(avg_conf)
        else:
            unknown_confidences.append(avg_conf)

        status = "✓" if (is_known and avg_conf > 0.5) or (not is_known and avg_conf < 0.5) else "✗"
        print(f"  {status} {label}")
        print(f"    Pewność: {avg_conf:.1%}")

        calibration_results.append({
            "prompt": prompt,
            "is_known": is_known,
            "avg_confidence": avg_conf,
            "label": label,
        })

    # Podsumowanie
    avg_known = sum(known_confidences) / max(len(known_confidences), 1)
    avg_unknown = sum(unknown_confidences) / max(len(unknown_confidences), 1)
    print(f"\n  Średnia pewność na ZNANYCH: {avg_known:.1%}")
    print(f"  Średnia pewność na NOWYCH:  {avg_unknown:.1%}")
    print(f"  Różnica: {avg_known - avg_unknown:+.1%}")

    if avg_known > avg_unknown:
        print("  → Model jest lepiej skalibrowany (wyższa pewność na znanych)")
    else:
        print("  → Model jest źle skalibrowany (pewność nie koreluje z wiedzą)")

    return calibration_results


# =============================================================================
# GENEROWANIE WYKRESÓW
# =============================================================================

def generate_plots(train_results: dict, test_results: dict, output_dir: str = "benchmark_results"):
    """Generuje wykresy porównawcze."""

    if not HAS_MATPLOTLIB:
        print("[!] Pomijam wykresy (brak matplotlib)")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Styl wykresów
    plt.rcParams.update({
        'figure.figsize': (10, 6),
        'font.size': 11,
        'axes.grid': True,
        'grid.alpha': 0.3,
    })

    # --- WYKRES 1: Loss podczas treningu ---
    fig, ax = plt.subplots()
    epochs = range(1, len(train_results["constrained"]["loss_history"]) + 1)
    ax.plot(epochs, train_results["constrained"]["loss_history"],
            label="Constrained (z wadami)", color="#e74c3c", linewidth=2)
    ax.plot(epochs, train_results["standard"]["loss_history"],
            label="Standard (bez wad)", color="#3498db", linewidth=2)
    ax.set_xlabel("Epoka")
    ax.set_ylabel("Loss")
    ax.set_title("Krzywa uczenia: Constrained vs Standard")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "01_training_loss.png"), dpi=150)
    plt.close()
    print(f"  Zapisano: {output_dir}/01_training_loss.png")

    # --- WYKRES 2: Recykling myślenia w czasie ---
    if train_results["constrained"]["recycle_history"]:
        fig, ax = plt.subplots()
        ax.plot(epochs, train_results["constrained"]["recycle_history"],
                color="#e74c3c", linewidth=2)
        ax.set_xlabel("Epoka")
        ax.set_ylabel("Średnia liczba recykli")
        ax.set_title("Jak głęboko model myśli w trakcie treningu?")
        ax.axhline(y=1, color='gray', linestyle='--', alpha=0.5, label="Minimum (1 przejście)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "02_thinking_depth.png"), dpi=150)
        plt.close()
        print(f"  Zapisano: {output_dir}/02_thinking_depth.png")

    # --- WYKRES 3: Porównanie keyword hit rate per kategoria ---
    categories = list(test_results["constrained"].keys())
    c_hits = []
    s_hits = []
    for cat in categories:
        c_avg = sum(r["keyword_hit"] for r in test_results["constrained"][cat]) / max(len(test_results["constrained"][cat]), 1)
        s_avg = sum(r["keyword_hit"] for r in test_results["standard"][cat]) / max(len(test_results["standard"][cat]), 1)
        c_hits.append(c_avg)
        s_hits.append(s_avg)

    x = range(len(categories))
    width = 0.35
    fig, ax = plt.subplots()
    bars1 = ax.bar([i - width/2 for i in x], c_hits, width, label="Constrained", color="#e74c3c", alpha=0.8)
    bars2 = ax.bar([i + width/2 for i in x], s_hits, width, label="Standard", color="#3498db", alpha=0.8)
    ax.set_ylabel("Keyword Hit Rate")
    ax.set_title("Trafność odpowiedzi per kategoria")
    ax.set_xticks(list(x))
    ax.set_xticklabels(categories)
    ax.legend()
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "03_keyword_hits.png"), dpi=150)
    plt.close()
    print(f"  Zapisano: {output_dir}/03_keyword_hits.png")

    # --- WYKRES 4: Spójność odpowiedzi ---
    c_coherence = []
    s_coherence = []
    for cat in categories:
        c_avg = sum(r["coherence"] for r in test_results["constrained"][cat]) / max(len(test_results["constrained"][cat]), 1)
        s_avg = sum(r["coherence"] for r in test_results["standard"][cat]) / max(len(test_results["standard"][cat]), 1)
        c_coherence.append(c_avg)
        s_coherence.append(s_avg)

    fig, ax = plt.subplots()
    bars1 = ax.bar([i - width/2 for i in x], c_coherence, width, label="Constrained", color="#e74c3c", alpha=0.8)
    bars2 = ax.bar([i + width/2 for i in x], s_coherence, width, label="Standard", color="#3498db", alpha=0.8)
    ax.set_ylabel("Spójność (unique/total words)")
    ax.set_title("Spójność odpowiedzi (czy model się nie zapętla?)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(categories)
    ax.legend()
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "04_coherence.png"), dpi=150)
    plt.close()
    print(f"  Zapisano: {output_dir}/04_coherence.png")


# =============================================================================
# RAPORT MARKDOWN (do GitHuba)
# =============================================================================

def generate_report(train_results: dict, test_results: dict,
                    memory_results, thinking_results, calibration_results,
                    output_dir: str = "benchmark_results"):
    """Generuje raport w Markdown gotowy do wrzucenia na GitHuba."""

    os.makedirs(output_dir, exist_ok=True)

    c = train_results["constrained"]
    s = train_results["standard"]

    report = f"""# Constrained Transformer — Wyniki benchmarku

## Idea
Transformer z celowymi ograniczeniami inspirowanymi ludzkim mózgiem:
1. **Ograniczona pamięć** — model może zapamiętać tylko {c["model"].config.memory_slots} tokenów
2. **Recykling myślenia** — {c["model"].config.n_layers} warstwy zapętlone max {c["model"].config.max_recycles}x
3. **Budżet uwagi** — pełna uwaga tylko na {c["model"].config.attention_budget:.0%} tokenów
4. **Głowa niepewności** — model raportuje swoją pewność
5. **Zapominanie** — słabe wagi zanikają w czasie

## Konfiguracja eksperymentu

| Parametr | Constrained | Standard |
|----------|------------|----------|
| Parametry | {c["params"]:,} | {s["params"]:,} |
| Czas treningu | {c["train_time"]:.1f}s | {s["train_time"]:.1f}s |
| Końcowy loss | {c["loss_history"][-1]:.4f} | {s["loss_history"][-1]:.4f} |
| Urządzenie | {c["model"].config.device} | {c["model"].config.device} |

## Wyniki

### Krzywa uczenia
![Training Loss](01_training_loss.png)

### Głębokość myślenia w czasie
![Thinking Depth](02_thinking_depth.png)

### Trafność odpowiedzi
![Keyword Hits](03_keyword_hits.png)

### Spójność odpowiedzi
![Coherence](04_coherence.png)

## Szczegółowe wyniki testów

"""

    # Dodaj wyniki per kategoria
    for model_name in ["constrained", "standard"]:
        report += f"### Model: {model_name.upper()}\n\n"
        for category, results_list in test_results[model_name].items():
            report += f"**{category}:**\n\n"
            for r in results_list:
                conf_str = f" | Pewność: {r['confidence']:.1%}" if r['confidence'] is not None else ""
                rec_str = f" | Recykle: {r['recycles']:.0f}" if r['recycles'] is not None else ""
                report += f"- `{r['prompt']}` → `{r['response'][:60]}` "
                report += f"(hit: {r['keyword_hit']:.0%}{conf_str}{rec_str})\n"
            report += "\n"

    # Kalibracja pewności
    if calibration_results:
        report += "## Kalibracja pewności\n\n"
        report += "Czy model jest mniej pewny na pytaniach których nie zna?\n\n"
        report += "| Pytanie | Znane? | Pewność |\n"
        report += "|---------|--------|--------|\n"
        for r in calibration_results:
            known = "✓" if r["is_known"] else "✗"
            report += f"| {r['prompt'][:40]} | {known} | {r['avg_confidence']:.1%} |\n"

    # Wnioski
    report += """
## Wnioski

> TODO: Uzupełnij po analizie wyników
>
> Pytania do odpowiedzenia:
> 1. Czy constrained model osiąga porównywalny loss do standardowego?
> 2. Czy model adaptuje głębokość myślenia do trudności pytania?
> 3. Czy głowa pewności jest dobrze skalibrowana?
> 4. Jak ograniczona pamięć wpływa na jakość przy długich kontekstach?
> 5. Czy "wady" wymuszają ciekawsze strategie w modelu?

## Jak powtórzyć eksperyment

```bash
pip install torch matplotlib numpy
python constrained_transformer.py   # Trenuj model z wadami
python benchmark.py                  # Uruchom benchmark
```

Wyniki zapisywane w: `benchmark_results/`
"""

    report_path = os.path.join(output_dir, "REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n  Raport zapisany: {report_path}")
    return report_path


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║     BENCHMARK: Constrained vs Standard Transformer      ║
    ╚══════════════════════════════════════════════════════════╝
    """)

    # Konfiguracja (taka sama dla obu modeli)
    config = ConstrainedConfig(
        d_model=128,
        n_heads=4,
        d_ff=256,
        memory_slots=16,
        n_layers=2,
        max_recycles=4,
        attention_budget=0.5,
        confidence_penalty_weight=0.3,
        weight_decay_rate=0.001,
        num_epochs=50,
        batch_size=16,
        learning_rate=3e-4,
    )

    # Przygotuj dane i tokenizer (wspólne)
    texts = create_training_data()
    tokenizer = SimpleTokenizer(config.vocab_size)
    tokenizer.build_vocab(texts)
    config.vocab_size = len(tokenizer.word_to_id)

    # 1. Trenuj oba modele
    train_results = train_both_models(config, texts, tokenizer)

    # 2. Uruchom testy
    test_results = run_tests(train_results, tokenizer)

    # 3. Testy specjalne "wad"
    print("\n" + "=" * 60)
    print("TESTY SPECJALNE MECHANIZMÓW")
    print("=" * 60)

    memory_results = test_memory_gate(train_results, tokenizer)
    thinking_results = test_thinking_depth(train_results, tokenizer)
    calibration_results = test_confidence_calibration(train_results, tokenizer)

    # 4. Wykresy
    print("\n" + "=" * 60)
    print("GENERUJĘ WYKRESY")
    print("=" * 60)
    generate_plots(train_results, test_results)

    # 5. Raport markdown
    print("\n" + "=" * 60)
    print("GENERUJĘ RAPORT")
    print("=" * 60)
    generate_report(train_results, test_results, memory_results, thinking_results, calibration_results)

    # Podsumowanie
    c = train_results["constrained"]
    s = train_results["standard"]
    print("\n" + "=" * 60)
    print("PODSUMOWANIE")
    print("=" * 60)
    print(f"  Constrained: {c['params']:,} param | loss {c['loss_history'][-1]:.4f} | {c['train_time']:.1f}s")
    print(f"  Standard:    {s['params']:,} param | loss {s['loss_history'][-1]:.4f} | {s['train_time']:.1f}s")
    print(f"\n  Wyniki w: benchmark_results/")
    print(f"  Raport:   benchmark_results/REPORT.md")
    print("\n  Gotowe! Wrzuć folder benchmark_results/ na GitHuba.")
