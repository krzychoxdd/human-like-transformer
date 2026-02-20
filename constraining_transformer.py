"""
=============================================================================
CONSTRAINED TRANSFORMER — "Model z ludzkimi wadami"
=============================================================================

Transformer który ma wbudowane ograniczenia inspirowane ludzkim mózgiem:

1. OGRANICZONA PAMIĘĆ — model nie widzi całego kontekstu, tylko wybrane
   fragmenty które sam uznał za ważne (memory gate)
2. OGRANICZONA GŁĘBOKOŚĆ MYŚLENIA — tylko 2 warstwy, ale mogą się zapętlić
   max N razy (recykling myśli). Model sam decyduje ile razy "pomyśleć"
3. BUDŻET UWAGI — attention jest kosztowne, model nie może patrzeć
   na wszystko z taką samą intensywnością
4. ZAPOMINANIE — nieużywane ścieżki neuronowe powoli zanikają
5. NIEPEWNOŚĆ — model musi powiedzieć jak bardzo jest pewny odpowiedzi

Wymagania:
    pip install torch numpy

Użycie:
    python constrained_transformer.py

Autor: Krzysztof + Claude Opus 4.6
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import os
import json
from collections import Counter

# =============================================================================
# KONFIGURACJA — tutaj ustawiasz parametry modelu i treningu
# =============================================================================

class Config:
    # --- Rozmiar modelu ---
    vocab_size = 512          # ile różnych tokenów model zna (mały słownik)
    embed_dim = 128           # wymiar wektorów embeddingu (jak "szeroki" jest model)
    num_heads = 4             # ile głów attention (ile "perspektyw" naraz)
    ff_dim = 256              # wymiar warstwy feedforward (ukryta warstwa)

    # --- LUDZKIE OGRANICZENIA ---
    memory_slots = 16         # ile tokenów z przeszłości model może pamiętać
                              # (reszta jest KASOWANA — model musi wybrać co ważne)
    max_think_steps = 4       # ile razy max może przepuścić myśl przez warstwy
                              # (budżet "głębokości myślenia")
    attention_budget = 0.7    # ile % tokenów model może "zobaczyć" w attention
                              # (1.0 = widzi wszystko, 0.5 = widzi połowę)
    forget_rate = 0.001       # jak szybko nieużywane wagi zanikają (0 = nie zapomina)
    confidence_penalty = 0.5  # kara za bycie pewnym i pomylenie się

    # --- Trening ---
    batch_size = 32           # ile przykładów na raz
    learning_rate = 3e-4      # szybkość uczenia
    num_epochs = 50           # ile epok treningu
    seq_len = 64              # długość sekwencji (ile tokenów model widzi naraz)
    device = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# TOKENIZER — prosty tokenizer znakowy (char-level)
# =============================================================================
# W prawdziwym modelu użyłbyś BPE (jak GPT), ale dla prototypu
# wystarczy mapowanie znak → liczba.

class CharTokenizer:
    """
    Prosty tokenizer: każdy znak to osobny token.
    Np. "cześć" → [34, 122, 48, 156, 35]
    """

    def __init__(self):
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0

    def fit(self, text):
        """Buduje słownik z tekstu treningowego."""
        # Zbieramy wszystkie unikalne znaki
        chars = sorted(set(text))
        # Specjalne tokeny
        self.char_to_idx = {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3}
        for i, ch in enumerate(chars):
            self.char_to_idx[ch] = i + 4  # +4 bo mamy 4 specjalne tokeny
        self.idx_to_char = {v: k for k, v in self.char_to_idx.items()}
        self.vocab_size = len(self.char_to_idx)
        print(f"[Tokenizer] Słownik: {self.vocab_size} tokenów (znaków)")

    def encode(self, text):
        """Zamienia tekst na listę liczb."""
        return [self.char_to_idx.get(ch, 1) for ch in text]  # 1 = <UNK>

    def decode(self, indices):
        """Zamienia listę liczb z powrotem na tekst."""
        return "".join(self.idx_to_char.get(idx, "?") for idx in indices)


# =============================================================================
# MODUŁ 1: MEMORY GATE — ograniczona pamięć z selekcją
# =============================================================================
# Zamiast widzieć cały kontekst, model wybiera tylko K najważniejszych
# tokenów do zapamiętania. Reszta jest kasowana bezpowrotnie.
# To zmusza model do nauki priorytetyzacji — co jest ważne, a co nie.

class MemoryGate(nn.Module):
    """
    Bramka pamięci — ocenia każdy token i wybiera top-K do zapamiętania.

    Wejście: sekwencja tokenów [batch, seq_len, embed_dim]
    Wyjście: skompresowana pamięć [batch, memory_slots, embed_dim]

    Model uczy się które tokeny są warte zapamiętania.
    """

    def __init__(self, config):
        super().__init__()
        self.memory_slots = config.memory_slots

        # Sieć która ocenia "ważność" każdego tokenu (skalar 0-1)
        self.importance_scorer = nn.Sequential(
            nn.Linear(config.embed_dim, config.embed_dim // 2),
            nn.Tanh(),
            nn.Linear(config.embed_dim // 2, 1),
        )

    def forward(self, x):
        """
        x: [batch, seq_len, embed_dim]
        Zwraca: [batch, memory_slots, embed_dim] — tylko najważniejsze tokeny
                 + scores ważności (do wizualizacji / debugowania)
        """
        batch_size, seq_len, embed_dim = x.shape

        # Oblicz ważność każdego tokenu
        scores = self.importance_scorer(x)
        scores = scores.squeeze(-1)  # [batch, seq_len]

        # Ile slotów pamięci możemy wypełnić (nie więcej niż mamy tokenów)
        k = min(self.memory_slots, seq_len)

        # Wybierz top-K najważniejszych tokenów
        topk_scores, topk_indices = torch.topk(scores, k, dim=-1)

        # Zbierz wybrane tokeny
        topk_indices_expanded = topk_indices.unsqueeze(-1).expand(-1, -1, embed_dim)
        memory = torch.gather(x, 1, topk_indices_expanded)

        # Ważność jako wagi — ważniejsze wspomnienia mają silniejszy wpływ
        memory_weights = F.softmax(topk_scores, dim=-1)
        memory = memory * memory_weights.unsqueeze(-1)

        return memory, scores


# =============================================================================
# MODUŁ 2: BUDGETED ATTENTION — uwaga z ograniczonym budżetem
# =============================================================================
# Standardowy attention patrzy na WSZYSTKIE tokeny jednakowo.
# Nasz model ma budżet — może "zobaczyć" tylko część tokenów.
# Musi nauczyć się na co warto patrzeć.

class BudgetedAttention(nn.Module):
    """
    Multi-head attention z budżetem uwagi.

    Zamiast patrzeć na wszystkie tokeny, model maskuje te
    na które "nie stać go patrzeć".
    """

    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.embed_dim // config.num_heads
        self.attention_budget = config.attention_budget

        # Standardowe projekcje Q, K, V
        self.q_proj = nn.Linear(config.embed_dim, config.embed_dim)
        self.k_proj = nn.Linear(config.embed_dim, config.embed_dim)
        self.v_proj = nn.Linear(config.embed_dim, config.embed_dim)
        self.out_proj = nn.Linear(config.embed_dim, config.embed_dim)

        # Sieć która decyduje GDZIE patrzeć
        self.attention_gate = nn.Linear(self.head_dim, 1)

    def forward(self, x):
        """
        x: [batch, seq_len, embed_dim]
        Zwraca: [batch, seq_len, embed_dim]
        """
        batch, seq_len, _ = x.shape

        # Projekcje Q, K, V i podział na głowy
        Q = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # --- BUDŻET UWAGI ---
        gate_scores = self.attention_gate(K).squeeze(-1)  # [batch, num_heads, seq_len]

        # Ile tokenów model "może sobie pozwolić" zobaczyć
        budget_k = max(1, int(seq_len * self.attention_budget))

        if self.training:
            # Szum podczas treningu — eksploracja
            noise = torch.randn_like(gate_scores) * 0.1
            gate_scores = gate_scores + noise

        # Wybierz top-K kluczy na które model będzie patrzył
        _, top_indices = torch.topk(gate_scores, budget_k, dim=-1)

        # Maska: -inf dla tokenów poza budżetem
        mask = torch.full((batch, self.num_heads, seq_len), float("-inf"), device=x.device)
        mask.scatter_(-1, top_indices, 0.0)

        # Scaled dot-product attention z maską budżetową
        scale = math.sqrt(self.head_dim)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale

        # Maska budżetowa
        mask = mask.unsqueeze(2).expand_as(attn_scores)
        attn_scores = attn_scores + mask

        # Maska przyczynowa (model nie widzi przyszłości)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device) * float("-inf"),
            diagonal=1
        )
        attn_scores = attn_scores + causal_mask

        # Softmax + ważona suma
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        out = torch.matmul(attn_weights, V)

        # Łączymy głowy z powrotem
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.out_proj(out)


# =============================================================================
# MODUŁ 3: RECYCLING BLOCK — ograniczone warstwy z recyklem
# =============================================================================
# Zamiast 12 warstw jak w GPT, mamy 2 warstwy które mogą się zapętlić.
# Model sam decyduje ile razy "pomyśleć" — od 1 do max_think_steps.

class ThinkingBlock(nn.Module):
    """
    Blok myślenia: attention + feedforward + mechanizm "czy myśleć dalej?"
    """

    def __init__(self, config):
        super().__init__()
        self.attention = BudgetedAttention(config)
        self.ff = nn.Sequential(
            nn.Linear(config.embed_dim, config.ff_dim),
            nn.GELU(),
            nn.Linear(config.ff_dim, config.embed_dim),
        )
        self.norm1 = nn.LayerNorm(config.embed_dim)
        self.norm2 = nn.LayerNorm(config.embed_dim)

        # "Czy muszę myśleć dalej?" — halting mechanism
        self.halt_prob = nn.Sequential(
            nn.Linear(config.embed_dim, config.embed_dim // 4),
            nn.Tanh(),
            nn.Linear(config.embed_dim // 4, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """Jedno przejście przez blok myślenia."""
        x = x + self.attention(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x

    def get_halt_probability(self, x):
        """Czy model chce przestać myśleć?"""
        pooled = x.mean(dim=1)
        return self.halt_prob(pooled)


class RecyclingThinkingEngine(nn.Module):
    """
    Silnik myślenia z recyklem warstw.
    Dwa bloki przepuszczane w pętli 1-N razy.
    Model sam decyduje kiedy przestać (Adaptive Computation Time).
    """

    def __init__(self, config):
        super().__init__()
        self.max_steps = config.max_think_steps
        self.block1 = ThinkingBlock(config)
        self.block2 = ThinkingBlock(config)

    def forward(self, x):
        """
        Zwraca: wynik myślenia + ile kroków model użył
        """
        batch_size = x.shape[0]
        device = x.device

        # ACT: Adaptive Computation Time
        halting_prob = torch.zeros(batch_size, 1, device=device)
        n_updates = torch.zeros(batch_size, 1, device=device)
        accumulated = torch.zeros_like(x)

        for step in range(self.max_steps):
            # Przepuść przez oba bloki
            x = self.block1(x)
            x = self.block2(x)

            # Czy chcemy się zatrzymać?
            p = self.block1.get_halt_probability(x)

            # Które elementy w batchu jeszcze "myślą"
            still_thinking = (halting_prob < 1.0).float()

            # Aktualizuj prawdopodobieństwo zatrzymania
            new_halted = (halting_prob + p * still_thinking >= 1.0).float() * still_thinking
            halting_prob = halting_prob + p * still_thinking

            # Waga tego kroku
            step_weight = p * still_thinking + new_halted * (1.0 - halting_prob + p * still_thinking)
            step_weight = step_weight.unsqueeze(-1)

            accumulated = accumulated + step_weight * x
            n_updates = n_updates + still_thinking

            if (still_thinking == 0).all():
                break

        avg_steps = n_updates.mean().item() + 1
        return accumulated, avg_steps


# =============================================================================
# MODUŁ 4: CONFIDENCE HEAD — głowa pewności
# =============================================================================
# Model musi powiedzieć jak bardzo jest pewny. Pewny + błędny = duża kara.

class ConfidenceHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.embed_dim, config.embed_dim // 4),
            nn.Tanh(),
            nn.Linear(config.embed_dim // 4, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# =============================================================================
# GŁÓWNY MODEL: ConstrainedTransformer
# =============================================================================

class ConstrainedTransformer(nn.Module):
    """
    Transformer z ludzkimi ograniczeniami.

    1. Embedding tokenów + pozycji
    2. Memory Gate → kompresja do K najważniejszych tokenów
    3. Recycling Thinking Engine → 1-N przejść przez 2 bloki
    4. Głowa językowa (predykcja następnego tokenu)
    5. Głowa pewności (jak pewny jest model)
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_emb = nn.Embedding(config.seq_len * 2, config.embed_dim)

        self.memory_gate = MemoryGate(config)
        self.thinking_engine = RecyclingThinkingEngine(config)
        self.confidence_head = ConfidenceHead(config)

        self.output_norm = nn.LayerNorm(config.embed_dim)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

        self.apply(self._init_weights)

        print(f"[Model] Parametry: {sum(p.numel() for p in self.parameters()):,}")
        print(f"[Model] Pamięć: {config.memory_slots} slotów")
        print(f"[Model] Max kroków myślenia: {config.max_think_steps}")
        print(f"[Model] Budżet uwagi: {config.attention_budget*100:.0f}%")
        print(f"[Model] Tempo zapominania: {config.forget_rate}")
        print(f"[Model] Urządzenie: {config.device}")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):
        batch, seq_len = input_ids.shape
        device = input_ids.device

        # --- EMBEDDING ---
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, -1)
        x = self.token_emb(input_ids) + self.pos_emb(positions)

        # --- OGRANICZONA PAMIĘĆ ---
        memory, importance_scores = self.memory_gate(x)

        # Łączymy pamięć z bieżącym inputem
        x = torch.cat([memory, x], dim=1)

        # Pozycje dla rozszerzonej sekwencji
        extended_len = x.shape[1]
        extended_pos = torch.arange(extended_len, device=device).unsqueeze(0).expand(batch, -1)
        x = x + self.pos_emb(extended_pos)

        # --- MYŚLENIE Z RECYKLEM ---
        x, avg_think_steps = self.thinking_engine(x)

        # Wycinamy część odpowiadającą oryginalnemu inputowi
        x = x[:, -seq_len:, :]

        # --- PREDYKCJA ---
        x_norm = self.output_norm(x)
        logits = self.lm_head(x_norm)
        confidence = self.confidence_head(x_norm)

        metadata = {
            "avg_think_steps": avg_think_steps,
            "importance_scores": importance_scores,
        }

        return logits, confidence, metadata

    def forget(self):
        """
        MECHANIZM ZAPOMINANIA
        Nieużywane wagi powoli zanikają w kierunku zera.
        Jak w mózgu — nieużywane ścieżki słabną.
        """
        if self.config.forget_rate <= 0:
            return
        with torch.no_grad():
            for name, param in self.named_parameters():
                if param.requires_grad and "weight" in name:
                    param.data *= (1.0 - self.config.forget_rate)


# =============================================================================
# LOSS FUNCTION — z karą za fałszywą pewność
# =============================================================================

class ConstrainedLoss(nn.Module):
    """
    1. Cross-entropy — standardowa strata językowa
    2. Confidence penalty — kara za bycie pewnym i pomylenie się
    3. Thinking penalty — koszt za dodatkowe kroki myślenia
    """

    def __init__(self, config):
        super().__init__()
        self.confidence_penalty = config.confidence_penalty
        self.ce_loss = nn.CrossEntropyLoss(reduction="none")

    def forward(self, logits, targets, confidence, avg_think_steps):
        batch, seq_len, vocab = logits.shape

        ce = self.ce_loss(logits.view(-1, vocab), targets.view(-1))
        ce = ce.view(batch, seq_len)

        confidence_squeezed = confidence.squeeze(-1)
        conf_penalty = self.confidence_penalty * confidence_squeezed * ce

        think_cost = 0.01 * avg_think_steps

        total = ce.mean() + conf_penalty.mean() + think_cost

        return total, {
            "ce_loss": ce.mean().item(),
            "conf_penalty": conf_penalty.mean().item(),
            "think_cost": think_cost,
            "avg_confidence": confidence_squeezed.mean().item(),
        }


# =============================================================================
# PRZYGOTOWANIE DANYCH
# =============================================================================

def prepare_data(config, tokenizer):
    """
    Prosty zestaw danych — pary pytanie-odpowiedź.
    Dla prawdziwego modelu potrzebowałbyś milionów par.
    """

    qa_pairs = [
        ("jak masz na imie", "jestem model z ograniczeniami"),
        ("co potrafisz", "potrafie odpowiadac na pytania"),
        ("ile to dwa plus dwa", "dwa plus dwa to cztery"),
        ("jaki jest kolor nieba", "niebo jest niebieskie"),
        ("co to jest slonce", "slonce to gwiazda"),
        ("ile nog ma pies", "pies ma cztery nogi"),
        ("co to jest woda", "woda to zwiazek chemiczny"),
        ("jaki dzien jest dzisiaj", "nie wiem jaki jest dzien"),
        ("ile to trzy razy trzy", "trzy razy trzy to dziewiec"),
        ("co to jest komputer", "komputer to maszyna do obliczen"),
        ("kim jestes", "jestem sztuczna inteligencja z wadami"),
        ("co jesz", "nie jem bo jestem programem"),
        ("ile masz lat", "nie mam lat jestem modelem"),
        ("co lubisz", "lubie sie uczyc nowych rzeczy"),
        ("opowiedz zart", "nie umiem ale probuje"),
        ("jak sie uczysz", "ucze sie przez gradient i bledy"),
        ("co to jest ai", "ai to sztuczna inteligencja"),
        ("czy jestes madry", "mam ograniczenia wiec nie zawsze"),
        ("co to jest programowanie", "tworzenie instrukcji dla maszyn"),
        ("czym jest pamiec", "pamiec to zdolnosc przechowywania informacji"),
        ("dlaczego zapominasz", "mam ograniczona pamiec i musze wybierac"),
        ("co jest wazne", "to co pomaga odpowiedziec na pytanie"),
        ("ile to piec plus trzy", "piec plus trzy to osiem"),
        ("co to jest muzyka", "muzyka to zorganizowane dzwieki"),
        ("jaka jest pogoda", "nie mam dostepu do pogody"),
        ("co to jest ksiazka", "ksiazka to zapisane mysli i historie"),
        ("czy myslisz", "mysle w ograniczony sposob kilka krokow"),
        ("jak dzialasz", "przetwarzam tokeny przez warstwy uwagi"),
        ("co to jest matematyka", "matematyka to nauka o liczbach i strukturach"),
        ("czy masz uczucia", "nie mam uczuc jestem modelem"),
    ]

    text = ""
    for q, a in qa_pairs:
        text += f"P: {q}\nO: {a}\n\n"

    filler = """
model z ograniczeniami to model ktory ma wady jak czlowiek.
ma ograniczona pamiec wiec musi wybierac co zapamietac.
ma ograniczona ilosc krokow myslenia wiec musi byc efektywny.
nie jest pewny swoich odpowiedzi i wie o tym.
zapomina rzeczy ktorych nie uzywa czesto.
"""
    text += filler * 5

    tokenizer.fit(text)
    config.vocab_size = tokenizer.vocab_size

    encoded = tokenizer.encode(text)
    data = torch.tensor(encoded, dtype=torch.long)

    print(f"[Dane] Długość tekstu: {len(text)} znaków")
    print(f"[Dane] Tokenów: {len(encoded)}")

    return data


def get_batch(data, config):
    """Losuje batch danych treningowych."""
    max_start = len(data) - config.seq_len - 1
    if max_start <= 0:
        max_start = 1
    starts = torch.randint(0, max_start, (config.batch_size,))
    x = torch.stack([data[s:s + config.seq_len] for s in starts])
    y = torch.stack([data[s + 1:s + config.seq_len + 1] for s in starts])
    return x.to(config.device), y.to(config.device)


# =============================================================================
# TRENING
# =============================================================================

def train(model, data, config, tokenizer):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    loss_fn = ConstrainedLoss(config)

    print("\n" + "=" * 60)
    print("TRENING ROZPOCZĘTY")
    print("=" * 60)

    for epoch in range(config.num_epochs):
        model.train()
        total_loss = 0
        total_ce = 0
        total_conf = 0
        total_steps = 0
        num_batches = max(1, len(data) // (config.batch_size * config.seq_len))

        for batch_idx in range(num_batches):
            x, y = get_batch(data, config)
            logits, confidence, metadata = model(x)
            loss, loss_info = loss_fn(logits, y, confidence, metadata["avg_think_steps"])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_ce += loss_info["ce_loss"]
            total_conf += loss_info["avg_confidence"]
            total_steps += metadata["avg_think_steps"]

        n = num_batches
        avg_loss = total_loss / n
        avg_ce = total_ce / n
        avg_conf = total_conf / n
        avg_think = total_steps / n

        # --- ZAPOMINANIE ---
        model.forget()

        # --- RAPORT co 5 epok ---
        if epoch % 5 == 0 or epoch == config.num_epochs - 1:
            print(f"\n--- Epoka {epoch + 1}/{config.num_epochs} ---")
            print(f"  Loss:          {avg_loss:.4f}")
            print(f"  CE Loss:       {avg_ce:.4f}")
            print(f"  Pewność:       {avg_conf:.2%}")
            print(f"  Kroki myśl.:   {avg_think:.2f}")

            model.eval()
            with torch.no_grad():
                sample = generate(model, tokenizer, "P: kim jestes\nO:", config, max_tokens=50)
                print(f"  Przykład:      '{sample}'")

    print("\n" + "=" * 60)
    print("TRENING ZAKOŃCZONY")
    print("=" * 60)

    return model


# =============================================================================
# GENEROWANIE TEKSTU (INFERENCE)
# =============================================================================

def generate(model, tokenizer, prompt, config, max_tokens=100, temperature=0.8):
    """
    Generuje tekst token po tokenie.
    temperature: im wyższa tym bardziej "kreatywny" (losowy)
    """
    model.eval()
    device = config.device

    tokens = tokenizer.encode(prompt)
    generated = list(tokens)

    for _ in range(max_tokens):
        context = generated[-config.seq_len:]
        x = torch.tensor([context], dtype=torch.long, device=device)

        with torch.no_grad():
            logits, confidence, metadata = model(x)

        next_logits = logits[0, -1, :] / temperature
        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, 1).item()

        generated.append(next_token)

        decoded_so_far = tokenizer.decode(generated[len(tokens):])
        if "\n\n" in decoded_so_far or len(decoded_so_far) > max_tokens:
            break

    result = tokenizer.decode(generated[len(tokens):])
    if "\n\n" in result:
        result = result[:result.index("\n\n")]
    return result.strip()


# =============================================================================
# INTERAKTYWNY TRYB ROZMOWY
# =============================================================================

def chat(model, tokenizer, config):
    print("\n" + "=" * 60)
    print("TRYB ROZMOWY")
    print("Wpisz pytanie (lub 'quit' żeby wyjść)")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nTy: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("Do zobaczenia!")
            break

        if not user_input:
            continue

        prompt = f"P: {user_input}\nO:"

        model.eval()
        with torch.no_grad():
            response = generate(model, tokenizer, prompt, config, max_tokens=100)

            tokens_tensor = torch.tensor(
                [tokenizer.encode(prompt)[-config.seq_len:]],
                dtype=torch.long,
                device=config.device,
            )
            _, confidence, metadata = model(tokens_tensor)
            avg_conf = confidence.mean().item()
            think_steps = metadata["avg_think_steps"]

        print(f"Model: {response}")
        print(f"  [pewność: {avg_conf:.0%} | kroki myślenia: {think_steps:.1f}]")


# =============================================================================
# ZAPIS I WCZYTYWANIE MODELU
# =============================================================================

def save_model(model, tokenizer, config, path="model_checkpoint.pt"):
    torch.save({
        "model_state": model.state_dict(),
        "tokenizer_char_to_idx": tokenizer.char_to_idx,
        "tokenizer_idx_to_char": tokenizer.idx_to_char,
        "config": {k: v for k, v in vars(config).items() if not k.startswith("_")},
    }, path)
    print(f"[Zapis] Model zapisany do: {path}")


def load_model(path="model_checkpoint.pt"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = Config()
    for k, v in checkpoint["config"].items():
        setattr(config, k, v)
    tokenizer = CharTokenizer()
    tokenizer.char_to_idx = checkpoint["tokenizer_char_to_idx"]
    tokenizer.idx_to_char = {int(k): v for k, v in checkpoint["tokenizer_idx_to_char"].items()}
    tokenizer.vocab_size = len(tokenizer.char_to_idx)
    model = ConstrainedTransformer(config).to(config.device)
    model.load_state_dict(checkpoint["model_state"])
    print(f"[Wczytano] Model z: {path}")
    return model, tokenizer, config


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════╗
║          CONSTRAINED TRANSFORMER v0.1                     ║
║          "Model z ludzkimi wadami"                         ║
║                                                           ║
║  Ograniczenia:                                            ║
║  • Pamięć: 16 slotów (reszta kasowana)                    ║
║  • Myślenie: max 4 kroki (sam decyduje ile)               ║
║  • Uwaga: widzi 70% tokenów (reszta ukryta)               ║
║  • Zapominanie: nieużywane wagi zanikają                  ║
║  • Pewność: musi ocenić swoją pewność                     ║
╚═══════════════════════════════════════════════════════════╝
    """)

    config = Config()
    tokenizer = CharTokenizer()

    # Przygotuj dane
    data = prepare_data(config, tokenizer)

    # Stwórz model
    model = ConstrainedTransformer(config).to(config.device)

    # Trenuj
    model = train(model, data, config, tokenizer)

    # Zapisz
    save_model(model, tokenizer, config)

    # Przykładowe odpowiedzi
    print("\n" + "=" * 60)
    print("PRZYKŁADOWE ODPOWIEDZI PO TRENINGU")
    print("=" * 60)

    test_questions = [
        "kim jestes",
        "co potrafisz",
        "ile to dwa plus dwa",
        "czy masz uczucia",
        "dlaczego zapominasz",
    ]

    model.eval()
    for q in test_questions:
        prompt = f"P: {q}\nO:"
        with torch.no_grad():
            response = generate(model, tokenizer, prompt, config, max_tokens=80)
            tokens_tensor = torch.tensor(
                [tokenizer.encode(prompt)[-config.seq_len:]],
                dtype=torch.long,
                device=config.device,
            )
            _, confidence, metadata = model(tokens_tensor)
        print(f"\n  Ty: {q}")
        print(f"  Model: {response}")
        print(f"  [pewność: {confidence.mean().item():.0%} | myślenie: {metadata['avg_think_steps']:.1f} kroków]")

    # Tryb interaktywny
    print("\n")
    chat(model, tokenizer, config)
