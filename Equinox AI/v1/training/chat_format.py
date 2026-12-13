"""EquinoxAI sohbet biçimi — eğitim, değerlendirme ve inference için tek kaynak.

Bu modül, modelin gördüğü diyalog biçimini **tek bir yerde** tanımlar. Eğitim
verisi (``training/data/qa_chat/k3_chat_*.jsonl``), sohbet arayüzü
(``chat.py``) ve generation testleri aynı fonksiyonları kullanır; böylece
eğitim ile inference arasında biçim kayması oluşmaz.

Biçim (tokenizer'da gerçekten var olan metin; uydurma özel token yok)::

    Kullanıcı: Merhaba.
    EquinoxAI: Merhaba! Nasılsın?

    Kullanıcı: Python nedir?
    EquinoxAI: Python, genel amaçlı bir programlama dilidir.

Belge sonuna eğitimde ``<|im_end|>`` (151645) eklenir; bu token modelin
cevabı bitirmeyi öğrenmesi için hedef dizisinin **son** tokenıdır.
"""

from __future__ import annotations

from dataclasses import dataclass

USER_TAG = "Kullanıcı"
ASSISTANT_TAG = "EquinoxAI"
USER_PREFIX = f"{USER_TAG}: "
# P0-1: inference istemi burada biter; sonuna boşluk EKLENMEZ. Sondaki boşluk
# tokenizer'da tek başına 220 ("Ġ") tokenına dönüşüyor ve model bu tokenın
# ardından büyük oranda rakam üretiyordu.
ASSISTANT_PREFIX = f"{ASSISTANT_TAG}:"
# Eğitimde cevap metni bu ayırıcıdan sonra gelir; boşluk korunur ki
# "EquinoxAI: Merhaba" biçimi değişmesin.
ASSISTANT_TURN_PREFIX = f"{ASSISTANT_PREFIX} "

# Eğitimde belge sonuna eklenen özel tokenlar; dataset.py ile aynı sıra.
EOS_TOKENS = ("<|im_end|>", "<|endoftext|>")

# Diyalog metinlerinde kullanılan rol adları.
ROLES = ("user", "assistant")


def eos_token_id(tokenizer):
    """Konuşma belgesini bitiren EOS token id'si.

    Gerçek kimlikler: PAD 248044 (``<|endoftext|>``), BOS 248045,
    EOS 248046 (``<|im_end|>``). Çözümleme tokenizer'dan yapılır.

    PAD kimliği hiçbir durumda EOS olarak döndürülmez. Eski kod, EOS
    bulunamazsa ``<|endoftext|>`` yani PAD kimliğini döndürüyordu; bu, üretimin
    yanlış tokenla durmasına yol açabilirdi. Artık açık hata verilir.
    """
    inner = getattr(tokenizer, "tokenizer", tokenizer)
    resolver = getattr(inner, "token_to_id", None)
    if not callable(resolver):
        raise ValueError("Tokenizer 'token_to_id' sunmuyor; EOS kimliği çözülemedi")
    pad_id = resolver("<|endoftext|>")
    for name in EOS_TOKENS:
        token_id = resolver(name)
        if token_id is None:
            continue
        if pad_id is not None and token_id == pad_id:
            continue
        return token_id
    raise ValueError("EOS token kimliği bulunamadı; PAD kimliği EOS olarak kullanılmadı")


def render_turn(role: str, text: str) -> str:
    """Tek bir konuşma turunu eğitimdeki biçime çevirir."""
    if role not in ROLES:
        raise ValueError(f"Bilinmeyen rol: {role!r}")
    text = " ".join(str(text).split())
    if not text:
        raise ValueError("Boş konuşma turu yazılamaz")
    prefix = USER_PREFIX if role == "user" else ASSISTANT_TURN_PREFIX
    return prefix + text


def render_messages(messages) -> str:
    """``[(rol, metin), ...]`` listesini eğitim metnine çevirir.

    Son tur ``assistant`` ise metin cevabın sonunda biter (EOS dataset
    tarafından eklenir). Son tur ``user`` ise metin cevap başlangıcıyla
    biter; inference prompt'u budur.
    """
    if not messages:
        raise ValueError("Mesaj listesi boş olamaz")
    return "\n".join(render_turn(role, text) for role, text in messages)


def render_turn_preserving(role: str, text: str) -> str:
    """``render_turn`` ile aynı biçim, ancak satır sonlarını korur.

    ``render_turn`` gövdedeki tüm boşlukları tek boşluğa indirger; bu, çok
    satırlı kod bloklarını bozar. Bu yardımcı **aynen aynı etiketleri**
    kullanır, yalnızca gövde metnini satır satır korur: satır sonu ve girinti
    değişmez, baştaki/sondaki boş satırlar ile satır sonundaki boşluklar
    temizlenir. Biçim tek kaynakta kalır; ``render_turn`` davranışı aynıdır.
    """
    if role not in ROLES:
        raise ValueError(f"Bilinmeyen rol: {role!r}")
    lines = [line.rstrip() for line in str(text).replace("\r\n", "\n").split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    body = "\n".join(lines)
    if not body.strip():
        raise ValueError("Boş konuşma turu yazılamaz")
    prefix = USER_PREFIX if role == "user" else ASSISTANT_TURN_PREFIX
    # Etiketle başlayan devam satırı ayrıştırıcıyı bozar; bu üretim hatasıdır.
    for line in lines[1:]:
        if _line_turn(line) is not None:
            raise ValueError(
                f"Tur gövdesinde rol etiketiyle başlayan satır var: {line[:40]!r}")
    return prefix + body


def render_messages_preserving(messages) -> str:
    """``render_messages`` ile aynı biçim, satır sonlarını koruyarak."""
    if not messages:
        raise ValueError("Mesaj listesi boş olamaz")
    return "\n".join(render_turn_preserving(role, text) for role, text in messages)


def build_prompt(history, message: str) -> str:
    """Inference prompt'u: geçmiş turlar + son kullanıcı mesajı + cevap başlangıcı.

    ``history``: ``[(kullanıcı_metni, asistan_metni), ...]`` biçiminde geçmiş.
    Dönen metin her zaman ``EquinoxAI:`` ile biter (sonda boşluk yok), çünkü
    model oradan devam eder. Sondaki boşluk eklenirse tokenizer bunu tek
    başına 220 tokenına çevirir ve "boşluk → rakam" istatistiği devreye girer.
    """
    parts = []
    for user_text, assistant_text in history:
        parts.append(render_turn("user", user_text))
        parts.append(render_turn("assistant", assistant_text))
    parts.append(render_turn("user", message))
    return "\n".join(parts) + "\n" + ASSISTANT_PREFIX


def encode_prompt(tokenizer, history, message: str, max_tokens: int):
    """Prompt'u tokenize eder ve ``max_tokens`` sınırına sığdırır.

    Önce en eski konuşma turları düşürülür (biçim korunur). Tek mesaj bile
    sığmıyorsa yalnızca son mesajın gövdesi soldan kırpılır; ``Kullanıcı:``
    etiketi ve ``EquinoxAI:`` cevap başlangıcı her zaman korunur.
    """
    if max_tokens < 8:
        raise ValueError("max_tokens çok küçük")

    history = list(history)
    while True:
        prompt = build_prompt(history, message)
        ids = tokenizer.encode(prompt)
        if len(ids) <= max_tokens:
            return ids, prompt
        if not history:
            break
        history.pop(0)

    tail = tokenizer.encode(ASSISTANT_PREFIX)
    head = tokenizer.encode(USER_PREFIX)
    body_ids = tokenizer.encode(" ".join(str(message).split()))
    budget = max_tokens - len(tail) - len(head)
    if budget < 1:
        raise ValueError("max_tokens, etiketler için bile yetersiz")
    ids = head + body_ids[-budget:] + tail
    return ids[-max_tokens:], tokenizer.decode(ids[-max_tokens:])


def completion_is_empty(text: str) -> bool:
    """Üretilen cevabın anlamlı içerik taşıyıp taşımadığı."""
    stripped = text.strip()
    if not stripped:
        return True
    return not any(ch.isalnum() for ch in stripped)


# ============================================================
# YAPISAL SOHBET AYRIŞTIRMASI VE LOSS MASKELEME (P1)
# ============================================================
#
# Maskeleme, token kimliği eşleştirmesiyle DEĞİL, mesaj yapısıyla yapılır.
# Sıra:
#   1. Metin, rol etiketlerine göre tur tur ayrıştırılır (parse_chat_turns).
#   2. Her tur için karakter aralığı kaydedilir.
#   3. Tokenizer'ın gerçek karakter offset'leri alınır.
#   4. Loss maskesi, token'ın kapladığı karakter aralığının tamamen
#      assistant bölgesinde olup olmadığından üretilir.
#
# Böylece "Kullanıcı" / "EquinoxAI" / "Kaynak:" gibi kelimelerin normal
# metinde geçmesi maskeyi etkilemez; yalnızca gerçek tur konumu belirler.


class ChatFormatError(ValueError):
    """Sohbet metni güvenilir biçimde ayrıştırılamadı."""


@dataclass(frozen=True)
class ChatTurn:
    role: str          # "user" | "assistant"
    body: str          # etiketten sonraki gövde (devam satırları dahil)
    start: int         # turu başlatan satırın ilk karakteri (etiket dahil)
    end: int           # turun bittiği konum (hariç); satır sonu "\n" dahil değil


def _line_turn(line: str):
    """Satır bir rol etiketiyle başlıyorsa (rol, gövde) döndürür."""
    for role, tag in (("user", USER_TAG), ("assistant", ASSISTANT_TAG)):
        prefix = tag + ":"
        if line.startswith(prefix):
            body = line[len(prefix):]
            if body.startswith(" "):
                body = body[1:]
            return role, body
    return None


def is_chat_text(text) -> bool:
    """Metin sohbet biçiminde mi (ilk dolu satır bir rol etiketiyle başlıyor)?"""
    if not isinstance(text, str):
        return False
    for line in text.split("\n"):
        if not line.strip():
            continue
        return _line_turn(line) is not None
    return False


def parse_chat_turns(text) -> list[ChatTurn]:
    """Sohbet metnini yapısal turlara ayırır.

    Biçim: her tur ``Kullanıcı:`` veya ``EquinoxAI:`` etiketiyle başlayan bir
    satırdır; tur gövdesi sonraki etikete kadar süren devam satırlarını da
    kapsar (kod blokları için). Turlar ``user, assistant, user, ...`` sırasında
    dönüşümlü olmalıdır. Boş gövde kabul edilir.

    Ayrıştırılamayan metin sessizce düz metin sayılmaz: ``ChatFormatError``
    yükseltilir.
    """
    if not isinstance(text, str) or not text.strip():
        raise ChatFormatError("Boş sohbet metni")
    turns: list[ChatTurn] = []
    role = None
    bodies: list[str] = []
    start = end = 0
    offset = 0
    for line in text.split("\n"):
        line_start = offset
        offset += len(line) + 1  # "\n"
        tag = _line_turn(line)
        if tag is not None:
            if role is not None:
                turns.append(ChatTurn(role, " ".join(bodies).strip(), start, end))
            role, body = tag
            bodies = [body.strip()] if body.strip() else []
            start = line_start
            end = line_start + len(line)
        elif line.strip():
            if role is None:
                raise ChatFormatError(
                    f"Rol etiketi olmayan içerik: {line.strip()[:60]!r}")
            bodies.append(line.strip())
            end = line_start + len(line)
        elif role is None:
            raise ChatFormatError("Sohbet metni rol etiketiyle başlamalı")
    if role is None:
        raise ChatFormatError("Hiçbir tur bulunamadı")
    turns.append(ChatTurn(role, " ".join(bodies).strip(), start, end))
    expected = "user"
    for turn in turns:
        if turn.role != expected:
            raise ChatFormatError(
                f"Turlar dönüşümlü değil: {expected!r} beklenirken {turn.role!r} geldi")
        expected = "assistant" if expected == "user" else "user"
    return turns


def assistant_eos_positions(text, tokenizer):
    """Her assistant turunun gövdesinden sonra EOS'un ekleneceği token sınırları.

    Dönen her değer, *orijinal* (EOS eklenmemiş) token dizisinde EOS'un
    **önüne** ekleneceği indekstir. Aynı indeks birden çok kez dönebilir.
    Testler ve denetim için genel bir yardımcı.
    """
    turns = parse_chat_turns(text)
    encoding = tokenizer.tokenizer.encode(text)
    offsets = list(encoding.offsets)
    positions = []
    for turn in turns:
        if turn.role != "assistant":
            continue
        pos = len(offsets)
        for index, (start, _end) in enumerate(offsets):
            if start >= turn.end:
                pos = index
                break
        positions.append(pos)
    return positions


def chat_token_labels(text, tokenizer, eos_token_id=None):
    """Sohbet metnini tokenize eder ve hedef loss maskesini üretir.

    Döndürür: ``(token_ids, keep)``; ``keep[i]`` True ise o hedef token loss'a
    girer. Kurallar:

    * Kullanıcı turunun tamamı (etiket + gövde) loss dışı.
    * Assistant turunun **gövdesi** (etiket sonrası metin) loss içinde;
      assistant **prefix** (``EquinoxAI:``) loss dışı.
    * Assistant turu sadece etiketi içeriyorsa (boş gövde), etiket korunur.
    * Her assistant turundan önceki satır sonu assistant bölgesine aittir
      (yapısal ayırıcı; kullanıcı içeriği taşımaz).
    * **Her assistant turunun gövdesinden hemen sonra** bir EOS eklenir ve
      loss içinde tutulur. Böylece model tek bir turu bitirmeyi öğrenir; aksi
      hâlde (yalnızca belge sonunda EOS) çok turlu belgelerde cevaptan sonra
      gelen ``Kullanıcı:`` dizisi öğrenilir ve model cevabını bitiremez,
      rol etiketine devam eder. Bu, EOS'u belge başına değil **tur başına**
      hedef hâline getirir (standart SFT davranışı).
    * Bir token yalnızca kapladığı karakter aralığının **tamamı** korunan
      bölgedeyse loss'a girer; sınırı aşan token güvenli tarafta maskelenir.
    """
    turns = parse_chat_turns(text)
    keep_chars = bytearray(len(text))
    for turn in turns:
        if turn.role != "assistant":
            continue
        start = turn.start
        if start > 0 and text[start - 1] == "\n":
            start -= 1
        end = turn.end
        # Turu bitiren satır sonu da yapısaldır; assistant cevabının son
        # tokenının (ör. ".\n") bölünmeden loss'a girmesini sağlar.
        if end < len(text) and text[end] == "\n":
            end += 1
        # Assistant prefix (EquinoxAI:) masked, gövde kept.
        prefix_len = len("EquinoxAI:")
        has_body = len(turn.body.strip()) > 0
        if has_body:
            # Prefix bölgesi [turn.start, turn.start + prefix_len) maskelenir;
            # geri kalanlar (ön newline, boşluk, gövde, arka newline) korunur.
            for index in range(start, end):
                if index < turn.start or index >= turn.start + prefix_len:
                    keep_chars[index] = 1
        else:
            for index in range(start, end):
                keep_chars[index] = 1
    encoding = tokenizer.tokenizer.encode(text)
    base_ids = list(encoding.ids)
    offsets = list(encoding.offsets)
    base_keep = [end > start and all(keep_chars[start:end])
                 for start, end in offsets]
    if eos_token_id is None:
        return base_ids, base_keep
    # Her assistant turunun gövdesinden hemen sonra EOS ekle (tur sonu).
    insert_before: dict[int, int] = {}
    for turn in turns:
        if turn.role != "assistant":
            continue
        pos = len(base_ids)
        for index, (start, _end) in enumerate(offsets):
            if start >= turn.end:
                pos = index
                break
        insert_before[pos] = insert_before.get(pos, 0) + 1
    ids: list[int] = []
    keep: list[bool] = []
    for index in range(len(base_ids) + 1):
        for _ in range(insert_before.get(index, 0)):
            ids.append(eos_token_id)
            keep.append(True)
        if index < len(base_ids):
            ids.append(base_ids[index])
            keep.append(base_keep[index])
    if not ids or ids[-1] != eos_token_id:
        ids.append(eos_token_id)
        keep.append(True)
    return ids, keep


def document_token_labels(text, tokenizer, eos_token_id=None):
    """Bir belge için ``(ids, keep)`` üretir.

    Sohbet metni ise yapısal maskeleme uygulanır; değilse normal causal-LM
    davranışı korunur (tüm tokenlar loss içinde). Sohbet gibi görünen ama
    ayrıştırılamayan metin reddedilir.
    """
    if is_chat_text(text):
        return chat_token_labels(text, tokenizer, eos_token_id)
    ids = list(tokenizer.encode(text))
    keep = [True] * len(ids)
    if eos_token_id is not None and (not ids or ids[-1] != eos_token_id):
        ids.append(eos_token_id)
        keep.append(True)
    return ids, keep
