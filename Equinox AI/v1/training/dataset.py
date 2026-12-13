"""Category-aware, document-level dataset loading for EquinoxAI training."""

from __future__ import annotations

import json
import hashlib
import math
import os
import random
import tempfile
from array import array
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch

from chat_format import document_token_labels


# Belge başına loss maskesi şeması; önbellek kimliğine dahil edilir.
MASKING_SCHEMA_VERSION = "p1-structural-v1"

# Token önbellek biçiminin sürümü. .i32/.i8 düzeni veya kimlik algoritması
# değişirse artırılır; eski cache'ler farklı cache_id aldığı için yeniden
# kullanılmaz.
# v4: tek-gruplu (ayırt edici olmayan başlık) kategorilerde belge düzeyi
# bölmeye geçildi; v3 cache'leri validation'sız (tamamı train) kaldığı için
# yeniden kullanılmamalıdır. Eski cache dizinleri silinmez, yalnızca yeni
# cache_id altında yeni cache oluşturulur.
# v5: split grup anahtarı içerik SHA-256'sına taşındı. v4 cache'lerindeki
# split başlık/URL/topic anahtarıyla üretildiği için aynı içerik iki tarafta
# bulunabiliyordu; bu cache'ler yeniden kullanılmamalıdır.
TOKEN_CACHE_VERSION = "token-cache-v5"

# Cache kökünde kimliği doğrulayan metadata dosyası.
CACHE_METADATA_FILENAME = "cache_metadata.json"

# Doğrulanmış cache'teki belge listesi. Varsa belgeler yeniden tokenize
# edilmeden kurulur (aynı kimlik, aynı .i32/.i8 dosyaları, aynı split).
CACHE_INDEX_FILENAME = "cache_index.json"

# Tokenizer dosyası okunamazsa kullanılan yedek yöntem adı.
TOKENIZER_FINGERPRINT_VERSION = "tokenizer-fingerprint-v1"


def tokenizer_fingerprint(tokenizer, eos_token_id=None):
    """Tokenizörü tanımlayan deterministik parmak izi.

    Alanlar: tokenizer dosyasının SHA-256'sı, vocabulary boyutu, PAD/EOS/BOS
    token id'leri ve cache'in eğitimde kullandığı EOS id'si. Tokenizer
    değiştiğinde bu sözlük değişir, dolayısıyla cache kimliği de değişir.
    """
    inner = getattr(tokenizer, "tokenizer", tokenizer)
    sha256 = None
    sha256_source = "unavailable"

    # 1) Tokenizer dosyası (tercih edilen): gerçek baytların hash'i.
    file_sha256 = getattr(tokenizer, "file_sha256", None)
    if callable(file_sha256):
        try:
            sha256 = str(file_sha256())
            sha256_source = "file"
        except OSError:
            sha256 = None
    if sha256 is None:
        path = getattr(tokenizer, "path", None)
        if path is not None:
            try:
                candidate = Path(path)
                if candidate.is_file():
                    sha256 = hashlib.sha256(candidate.read_bytes()).hexdigest()
                    sha256_source = "file"
            except OSError:
                sha256 = None

    # 2) Dosya yoksa serileştirilmiş tokenizer içeriği.
    if sha256 is None:
        to_str = getattr(inner, "to_str", None)
        if callable(to_str):
            try:
                sha256 = hashlib.sha256(to_str().encode("utf-8")).hexdigest()
                sha256_source = "serialized"
            except Exception:  # tokenizers sürümüne göre değişebilir
                sha256 = None

    def _token_id(content):
        resolver = getattr(inner, "token_to_id", None)
        if not callable(resolver):
            return None
        try:
            return resolver(content)
        except Exception:
            return None

    vocab_size = None
    get_vocab_size = getattr(inner, "get_vocab_size", None)
    if callable(get_vocab_size):
        try:
            vocab_size = int(get_vocab_size())
        except Exception:
            vocab_size = None

    return {
        "fingerprint_version": TOKENIZER_FINGERPRINT_VERSION,
        "tokenizer_sha256": sha256,
        "sha256_source": sha256_source,
        "vocab_size": vocab_size,
        "pad_id": _token_id("<|endoftext|>"),
        "bos_id": _token_id("<|im_start|>"),
        "eos_id": _token_id("<|im_end|>"),
        "cache_eos_id": eos_token_id,
    }


SOURCE_FILES_FINGERPRINT_VERSION = "source-files-v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_files_fingerprint(categories, source_root=None):
    """Kaynak veri dosyalarının içerik parmak izini üretir.

    ``categories`` içindeki ``files`` girdileri ve ``documents`` altındaki
    ``path`` alanları taranır. Her dosya için manifest köküne göre normalize
    edilmiş yol, bayt boyutu ve içerik SHA-256'sı kaydedilir. Kayıtlar yola
    göre sıralanır; böylece dosyaların manifestteki sırası değişse bile kimlik
    aynı kalır. Aynı dosya birden çok kez listelenirse bir kez sayılır.

    ``source_root`` verilmezse çalışma dizini kullanılır. Bulunamayan dosya
    ``missing`` olarak işaretlenir; kimlik yine deterministiktir (yükleme
    sırasında CategoryDataset ayrıca hata verir).
    """
    root = Path(source_root).resolve() if source_root is not None else Path.cwd().resolve()
    candidates: list[Path] = []
    if isinstance(categories, dict):
        for entry in categories.values():
            if not isinstance(entry, dict):
                continue
            for file_name in entry.get("files") or []:
                if isinstance(file_name, str) and file_name.strip():
                    candidates.append(Path(file_name))
            for document in entry.get("documents") or []:
                if isinstance(document, dict) and isinstance(document.get("path"), str):
                    candidates.append(Path(document["path"]))

    records: dict[str, dict] = {}
    for candidate in candidates:
        path = candidate if candidate.is_absolute() else root / candidate
        try:
            resolved = path.resolve(strict=False)
        except OSError:
            resolved = path.absolute()
        key = os.path.normcase(str(resolved))
        if key in records:
            continue
        try:
            relative = Path(os.path.relpath(resolved, root)).as_posix()
        except ValueError:  # farklı sürücü
            relative = resolved.as_posix()
        if relative.startswith("../"):
            relative = resolved.as_posix()
        record = {"path": relative}
        try:
            record["size"] = resolved.stat().st_size
            record["sha256"] = _sha256_file(resolved)
        except OSError:
            record["missing"] = True
        records[key] = record

    files = sorted(records.values(),
                   key=lambda item: (item["path"], item.get("size", -1),
                                     item.get("sha256", "")))
    combined = hashlib.sha256(
        json.dumps(files, ensure_ascii=False, sort_keys=True,
                   default=str).encode("utf-8")
    ).hexdigest()
    return {
        "version": SOURCE_FILES_FINGERPRINT_VERSION,
        "count": len(files),
        "files": files,
        "combined_sha256": combined,
    }


def _canonical_categories(categories):
    """Kimlik için dosya referanslarını sıradan bağımsız hale getirir.

    ``files`` listeleri ve ``documents`` içindeki ``path`` girdileri sıralanır.
    Böylece aynı dosyalar farklı sırada listelense de kimlik değişmez. Satır
    içi (inline) belgelerin sırası korunur; onların sırası veri kümesi
    semantiğinin parçasıdır.
    """
    if not isinstance(categories, dict):
        return categories
    canonical = {}
    for name, entry in categories.items():
        if not isinstance(entry, dict):
            canonical[name] = entry
            continue
        copy = dict(entry)
        files = copy.get("files")
        if isinstance(files, list):
            copy["files"] = sorted(files, key=lambda value: str(value))
        documents = copy.get("documents")
        if isinstance(documents, list):
            references = [item for item in documents
                          if isinstance(item, dict) and isinstance(item.get("path"), str)]
            inline = [item for item in documents
                      if not (isinstance(item, dict) and isinstance(item.get("path"), str))]
            references.sort(key=lambda item: item["path"])
            copy["documents"] = references + inline
        canonical[name] = copy
    return canonical


def cache_identity(categories, seq_len, tokenizer, *, eos_token_id, seed,
                   validation_fraction, masking_schema_version=MASKING_SCHEMA_VERSION,
                   cache_version=TOKEN_CACHE_VERSION, source_root=None):
    """``(cache_id, payload, fingerprint)`` üretir.

    Kimlik; kategori tanımı, pencere uzunluğu, EOS, tohum, validation oranı,
    maskeleme şeması, cache sürümü, tokenizer parmak izi **ve kaynak veri
    dosyalarının içerik parmak izi** üzerinden hesaplanır. Aynı girdiler aynı
    kimliği; farklı tokenizer, EOS veya dosya içeriği farklı kimliği verir.
    Dosyaların manifestteki sırası tek başına kimliği değiştirmez.
    """
    fingerprint = tokenizer_fingerprint(tokenizer, eos_token_id)
    source_files = source_files_fingerprint(categories, source_root)
    payload = {
        "categories": _canonical_categories(categories),
        "seq_len": seq_len,
        "eos": eos_token_id,
        "seed": seed,
        "validation_fraction": validation_fraction,
        "masking": masking_schema_version,
        "cache_version": cache_version,
        "tokenizer": fingerprint,
        "source_files": source_files,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16], payload, fingerprint


class DatasetConfigurationError(ValueError):
    """Veri kaybına yol açmaması gereken yapılandırma hatası."""

@dataclass
class TokenDocument:
    category: str
    path: Path
    token_count: int
    group: str = ""
    mask_path: Path | None = None

    def tokens(self) -> torch.Tensor:
        return torch.from_file(str(self.path), shared=False, size=self.token_count, dtype=torch.int32)

    def masks(self) -> torch.Tensor:
        """Kelime bazlı loss maskesi (1 = loss'a gir, 0 = maskele)."""
        if self.mask_path is None:
            return torch.ones(self.token_count, dtype=torch.int8)
        return torch.from_file(str(self.mask_path), shared=False,
                                size=self.token_count, dtype=torch.int8)


class CategoryDataset:
    """Stores token IDs on disk; only sampled windows are copied into RAM/GPU.

    Train/validation splitting is group-aware: all documents derived from the
    same source URL (or, for project-internal documents, the same topic) stay
    on the same side. Groups are shuffled with a fixed seed and validation
    groups are selected until roughly ``validation_fraction`` of the category's
    tokens is held out.
    """

    def __init__(self, categories, tokenizer, seq_len: int, seed: int = 42, validation_fraction: float = 0.1,
                 cache_dir: str | Path | None = None, eos_token_id: int | None = None,
                 manifest_dir: str | Path | None = None):
        if seq_len < 1:
            raise ValueError("seq_len must be positive")
        if not 0.0 < validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between 0 and 1")
        self.seq_len = seq_len
        self._tokenizer = tokenizer
        self.seed = seed
        self.validation_fraction = validation_fraction
        self.train_rng = random.Random(seed)
        self.validation_rng = random.Random(seed + 1)
        self.manifest_dir = Path(manifest_dir or Path.cwd()).resolve()
        self.eos_token_id = eos_token_id
        # P1: maskeleme şeması önbellek kimliğinin parçasıdır. Eski (maskesiz)
        # token önbellekleri yeniden kullanılmaz; her belge için .i8 maske
        # dosyası da üretilir. Kimlik ayrıca tokenizer parmak izini, cache ve
        # maskeleme şema sürümlerini içerir; farklı tokenizer eski cache'i
        # yanlışlıkla yeniden kullanamaz.
        cache_id, identity, fingerprint = cache_identity(
            categories, seq_len, tokenizer,
            eos_token_id=eos_token_id, seed=seed,
            validation_fraction=validation_fraction,
            source_root=self.manifest_dir)
        self.cache_id = cache_id
        self.cache_identity = identity
        self.tokenizer_fingerprint = fingerprint
        cache_base = Path(cache_dir) if cache_dir else Path(tempfile.mkdtemp(prefix="equinoxai_tokens_"))
        self.cache_root = cache_base / cache_id
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.stale_cache_files_discarded = 0
        self.cache_metadata_status = "new"
        self.cache_index_status = "none"
        self._prepare_cache_metadata()
        self.train: dict[str, list[TokenDocument]] = {}
        self.validation: dict[str, list[TokenDocument]] = {}
        # Eğitim örneklemesinin kategori dağılımı; ``sampling_summary`` ile
        # ölçülür. Validation için ayrı sayaç tutulmaz (doğal dağılım korunur).
        self.train_category_counts: Counter = Counter()
        # EOS ile biten (belge sonu) eğitim pencerelerinin sayısı.
        self.train_boundary_windows = 0
        self._validation_window_cache: dict[tuple, list[torch.Tensor]] = {}
        self.invalid_documents = 0
        self.short_documents = 0
        self.source_count = 0
        self.duplicate_sources = 0
        self._prepare(categories, validation_fraction, eos_token_id)

    # ------------------------------------------------------------------
    # Önbellek metadata'sı
    # ------------------------------------------------------------------

    def _prepare_cache_metadata(self):
        """Cache kökünün bu tokenizer/ayarlarla uyumunu doğrular.

        ``cache_metadata.json`` yoksa veya içeriği bu kimlikle uyuşmuyorsa
        dizindeki eski token dosyaları güvenli biçimde atılır ve metadata
        yeniden yazılır. Kimliği farklı eski cache dizinlerine dokunulmaz.
        """
        expected = {
            "cache_id": self.cache_id,
            "cache_version": TOKEN_CACHE_VERSION,
            "masking_schema_version": MASKING_SCHEMA_VERSION,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "identity": self.cache_identity,
        }
        meta_path = self.cache_root / CACHE_METADATA_FILENAME
        existing = None
        if meta_path.is_file():
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = None
            if existing == expected:
                self.cache_metadata_status = "reused"
                return
            self.cache_metadata_status = "mismatch"
        else:
            self.cache_metadata_status = "missing"

        self.stale_cache_files_discarded = self._discard_stale_files()
        temporary = meta_path.with_suffix(meta_path.suffix + ".tmp")
        temporary.write_text(json.dumps(expected, ensure_ascii=False, indent=2,
                                        sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, meta_path)

    # ------------------------------------------------------------------
    # Belge dizini (cache reuse)
    # ------------------------------------------------------------------

    def _load_cache_index(self, categories) -> bool:
        """Doğrulanmış cache dizininden belgeleri yeniden tokenize etmeden kurar.

        Dizin, kimliği doğrulanmış cache'teki .i32/.i8 dosyalarını listeler. Her
        dosyanın boyutu token sayısıyla karşılaştırılır; herhangi bir
        tutarsızlıkta ``False`` döner ve tam yeniden kurulum yapılır. Split
        ataması dosya adlarında saklıdır, bu yüzden dizin onu yeniden üretmez.
        """
        index_path = self.cache_root / CACHE_INDEX_FILENAME
        if not index_path.is_file():
            return False
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if payload.get("cache_id") != self.cache_id or payload.get("seq_len") != self.seq_len:
            return False
        entries = payload.get("documents")
        if not isinstance(entries, list) or not entries:
            return False
        train = {name: [] for name in categories}
        validation = {name: [] for name in categories}
        try:
            for entry in entries:
                category = entry["category"]
                split = entry["split"]
                if category not in categories or split not in {"train", "validation"}:
                    return False
                count = int(entry["tokens"])
                path = self.cache_root / entry["file"]
                mask_path = self.cache_root / entry["mask"]
                if not path.is_file() or not mask_path.is_file():
                    return False
                if path.stat().st_size != count * 4 or mask_path.stat().st_size != count:
                    return False
                document = TokenDocument(category, path, count, "", mask_path)
                (train if split == "train" else validation)[category].append(document)
        except (KeyError, TypeError, ValueError, OSError):
            return False
        self.train = train
        self.validation = validation
        self.source_count = int(payload.get("source_count", len(categories)))
        self.invalid_documents = int(payload.get("invalid_documents", 0))
        self.short_documents = int(payload.get("short_documents", 0))
        self.duplicate_sources = int(payload.get("duplicate_sources", 0))
        self.cache_index_status = "loaded"
        return True

    def _write_cache_index(self) -> None:
        """Belge dizinini yazar; başarısız olursa tam kurulum yolu korunur."""
        documents = []
        for split, pools in (("train", self.train), ("validation", self.validation)):
            for category, docs in pools.items():
                for document in docs:
                    documents.append({
                        "category": category,
                        "split": split,
                        "file": document.path.name,
                        "mask": document.mask_path.name if document.mask_path else "",
                        "tokens": document.token_count,
                    })
        payload = {
            "cache_id": self.cache_id,
            "seq_len": self.seq_len,
            "source_count": self.source_count,
            "invalid_documents": self.invalid_documents,
            "short_documents": self.short_documents,
            "duplicate_sources": self.duplicate_sources,
            "documents": documents,
        }
        index_path = self.cache_root / CACHE_INDEX_FILENAME
        try:
            temporary = index_path.with_suffix(index_path.suffix + ".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, index_path)
        except OSError:
            return
        self.cache_index_status = "written"

    def _discard_stale_files(self):
        """Yalnızca bu cache kökündeki eski token/maske dosyalarını siler."""
        removed = 0
        for path in sorted(self.cache_root.iterdir()):
            if path.is_file() and path.suffix in {".i32", ".i8", ".tmp"}:
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    # ------------------------------------------------------------------
    # Okuma
    # ------------------------------------------------------------------

    def _read_source_entries(self, source) -> Iterator[tuple[str, dict]]:
        """(metin, metadata) üretir; metadata kaynak grubunu belirlemede kullanılır."""
        if isinstance(source, str):
            yield source, {}
        elif isinstance(source, dict):
            if isinstance(source.get("text"), str):
                yield source["text"], dict(source)
            elif isinstance(source.get("path"), str):
                path = Path(source["path"])
                if not path.is_absolute():
                    path = self.manifest_dir / path
                for text, row_meta in self._read_file_entries(path):
                    meta = dict(source)
                    meta.update(row_meta)
                    meta["path"] = str(path)
                    yield text, meta

    @staticmethod
    def _read_file_entries(path: Path) -> Iterator[tuple[str, dict]]:
        if not path.is_file():
            raise FileNotFoundError(f"Document source not found: {path}")
        suffix = path.suffix.lower()
        if suffix not in {".json", ".jsonl", ".ndjson", ".txt", ".md"}:
            raise ValueError(f"Unsupported document format: {path}")
        if suffix in {".jsonl", ".ndjson"}:
            with path.open("r", encoding="utf-8-sig") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"Invalid JSONL row in {path}: {error}") from error
                    if isinstance(row, str):
                        yield row, {}
                    elif isinstance(row, dict) and isinstance(row.get("text"), str):
                        yield row["text"], {k: v for k, v in row.items() if k != "text"}
        elif suffix in {".txt", ".md"}:
            with path.open("r", encoding="utf-8-sig") as handle:
                paragraph = []
                for line in handle:
                    if line.strip():
                        paragraph.append(line.rstrip())
                    elif paragraph:
                        yield "\n".join(paragraph), {}
                        paragraph = []
                if paragraph:
                    yield "\n".join(paragraph), {}
        else:  # .json
            try:
                value = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError) as error:
                raise ValueError(f"Could not read JSON source {path}: {error}") from error
            rows = value if isinstance(value, list) else [value]
            for row in rows:
                if isinstance(row, str):
                    yield row, {}
                elif isinstance(row, dict) and isinstance(row.get("text"), str):
                    yield row["text"], {k: v for k, v in row.items() if k != "text"}

    # Geriye dönük uyumluluk: evaluate.py ve dış çağrılar metin bekler.
    def _read_document_source(self, source) -> Iterator[str]:
        for text, _ in self._read_source_entries(source):
            yield text

    @staticmethod
    def _read_file(path: Path) -> Iterator[str]:
        for text, _ in CategoryDataset._read_file_entries(path):
            yield text

    # ------------------------------------------------------------------
    # Bölme
    # ------------------------------------------------------------------

    @staticmethod
    def _group_key(meta: dict, category: str, source_index: int, manifest_dir: Path) -> str:
        # Belge düzeyinde split için açık grup anahtarı. Aynı belgenin tüm
        # turlarını tek birimde tutar; başlığı aynı olan farklı belgeleri
        # yanlışlıkla birleştirmez.
        split_group = meta.get("split_group")
        if isinstance(split_group, str) and split_group.strip():
            return f"split_group:{category}:{split_group.strip().casefold()}"
        url = meta.get("url")
        if isinstance(url, str) and url.strip():
            return "url:" + url.strip().casefold()
        source_path = meta.get("path")
        base = category
        if isinstance(source_path, str):
            base = str((manifest_dir / source_path).resolve()).casefold() \
                if not Path(source_path).is_absolute() else source_path.casefold()
        topic = meta.get("topic")
        if isinstance(topic, str) and topic.strip():
            return f"topic:{category}:{topic.strip().casefold()}"
        title = meta.get("title")
        if isinstance(title, str) and title.strip():
            return f"title:{category}:{title.strip().casefold()}"
        if isinstance(source_path, str):
            return "file:" + base
        return f"source:{category}:{source_index}"

    def _prepare(self, categories, validation_fraction, eos_token_id):
        # Doğrulanmış cache + dizin varsa belgeleri yeniden tokenize etme.
        if self.cache_metadata_status == "reused" and self._load_cache_index(categories):
            return
        for category, entry in categories.items():
            if not isinstance(entry, dict):
                continue
            sources = entry.get("documents", [])
            external_files = entry.get("files", [])
            if not isinstance(sources, list) or not isinstance(external_files, list):
                raise ValueError(f"Category '{category}' must use lists for documents and files")
            candidates = list(sources)
            for file_name in external_files:
                if not isinstance(file_name, str):
                    self.invalid_documents += 1
                    continue
                candidates.append({"path": file_name})

            unique_candidates = []
            seen_paths = set()
            for source in candidates:
                if isinstance(source, dict) and isinstance(source.get("path"), str):
                    candidate_path = Path(source["path"])
                    if not candidate_path.is_absolute():
                        candidate_path = self.manifest_dir / candidate_path
                    canonical = str(candidate_path.resolve()).casefold()
                    if canonical in seen_paths:
                        self.duplicate_sources += 1
                        continue
                    seen_paths.add(canonical)
                unique_candidates.append(source)
            candidates = unique_candidates
            self.source_count += len(candidates)

            # (grup, içerik özeti, tokenlar, maske, split ipucu)
            parsed: list[tuple[str, str, list[int], list[bool], str | None]] = []
            for source_index, source in enumerate(candidates):
                try:
                    for text, meta in self._read_source_entries(source):
                        text = text.strip()
                        if not text:
                            self.invalid_documents += 1
                            continue
                        # Grup anahtarını içerik düzeyine taşır; aynı metin
                        # iki split'e düşemez.
                        meta = dict(meta)
                        meta["content_sha256"] = hashlib.sha256(
                            text.encode("utf-8")).hexdigest()
                        ids, keep = self._encode_document(text, eos_token_id)
                        if len(ids) <= self.seq_len:
                            # Kept: sample_batch concatenates same-split documents
                            # to build a full context window without padding.
                            self.short_documents += 1
                        hint = meta.get("split")
                        if hint is not None and hint not in {"train", "validation"}:
                            raise DatasetConfigurationError(
                                f"Invalid split hint {hint!r}; expected 'train' or 'validation'"
                            )
                        group = self._group_key(meta, category, source_index, self.manifest_dir)
                        parsed.append((group, meta["content_sha256"], ids, keep, hint))
                except DatasetConfigurationError:
                    raise
                except (OSError, ValueError, TypeError) as error:
                    print(f"Invalid document in category '{category}': {error}")
                    self.invalid_documents += 1

            # Aynı metin asla iki split'e düşmemeli. Grup anahtarı (başlık,
            # topic, split_group) tek başına bunu garanti etmiyordu: aynı metin
            # farklı başlık ya da topic altında iki gruba düşebiliyordu. Bu
            # yüzden grup düğümleriyle içerik özetleri birleştirilir (union-find):
            # aynı metni paylaşan gruplar tek gruba indirgenir.
            parent: dict[str, str] = {}

            def find(node: str) -> str:
                parent.setdefault(node, node)
                root = node
                while parent[root] != root:
                    root = parent[root]
                while parent[node] != root:
                    parent[node], node = root, parent[node]
                return root

            def union(first: str, second: str) -> None:
                root_first, root_second = find(first), find(second)
                if root_first != root_second:
                    parent[root_second] = root_first

            for group, content, _ids, _keep, _hint in parsed:
                union(group, "sha256:" + content)
            parsed = [(find(group), content, ids, keep, hint)
                      for group, content, ids, keep, hint in parsed]

            # Kaynak gruplarını deterministik olarak böl.
            group_tokens: OrderedDict[str, int] = OrderedDict()
            group_hints: dict[str, str] = {}
            for group, _content, ids, keep, hint in parsed:
                group_tokens[group] = group_tokens.get(group, 0) + len(ids)
                if hint:
                    existing = group_hints.get(group)
                    if existing and existing != hint:
                        raise ValueError(
                            f"Category '{category}' group '{group}' has conflicting split hints"
                        )
                    group_hints[group] = hint
            # V5: bir kategorideki tüm satırlar aynı kategori düzeyi ``title``
            # değerini taşıdığında (ör. tüm qa_chat satırlarında "V5 qa_chat")
            # grup anahtarı her belge için aynı olur ve grup bölmesi tek gruba
            # düşer. Tek grup hiçbir zaman validation alamaz; bu yüzden eğitim
            # 100. adımdaki değerlendirmede "Categories without validation
            # documents" ile durur. Grup anahtarı ayırt edici değilse (tek grup
            # ve açık split ipucu yok) belgeler kendi gruplarına ayrılır: her
            # satır bağımsız bir belgedir, dolayısıyla sızıntı riski yoktur.
            if len(group_tokens) == 1 and len(parsed) > 1 and not group_hints:
                # Grup anahtarı ayırt edici değilse belgeler içerik özetine göre
                # ayrılır: aynı metin yine tek grupta kalır, sızıntı olmaz.
                document_groups = [f"doc:{category}:{content}"
                                   for _group, content, _ids, _keep, _hint in parsed]
                group_tokens = OrderedDict(
                    (name, len(ids)) for name, (_g, _c, ids, _k, _h)
                    in zip(document_groups, parsed))
                parsed = [(name, content, ids, keep, hint)
                          for name, (_g, content, ids, keep, hint)
                          in zip(document_groups, parsed)]

            # Açık split ipucu verilen kaynak grupları karıştırmaya girmez; bu,
            # yeni veri eklenirken mevcut train/validation atamasının değişmesini
            # önler (ör. K2 QA seti yalnızca train'e eklenir).
            forced_validation = {name for name, hint in group_hints.items()
                                 if hint == "validation"}
            forced_train = {name for name, hint in group_hints.items() if hint == "train"}
            keys = [name for name in group_tokens
                    if name not in forced_validation and name not in forced_train]
            rng = random.Random(f"{self.seed}:{category}:split")
            rng.shuffle(keys)
            validation_groups: set[str] = set(forced_validation)
            held = sum(group_tokens[name] for name in forced_validation)
            if len(keys) >= 2:
                total_tokens = sum(group_tokens.values())
                target = total_tokens * validation_fraction
                added: list[str] = []
                for key in keys:
                    if len(keys) - len(added) <= 1 or held >= target:
                        break
                    validation_groups.add(key)
                    added.append(key)
                    held += group_tokens[key]
                # Hedefi büyük ölçüde aşan son grubu geri al (grup bütünlüğü korunur).
                while len(added) > 1 and held - group_tokens[added[-1]] >= target * 0.9:
                    removed = added.pop()
                    held -= group_tokens[removed]
                    validation_groups.discard(removed)
                if not validation_groups and not forced_validation:  # aşırı büyük tek grup
                    validation_groups.add(keys[0])
            if parsed and all(group in validation_groups
                              for group, _, _, _, _ in parsed):
                raise ValueError(
                    f"Category '{category}' would have no training documents; "
                    "split hints and data are inconsistent"
                )

            train_docs: list[TokenDocument] = []
            validation_docs: list[TokenDocument] = []
            for group, _content, ids, keep, _hint in parsed:
                is_validation = group in validation_groups
                split_docs = validation_docs if is_validation else train_docs
                split_name = "validation" if is_validation else "train"
                split_docs.append(self._write_one(category, split_name, len(split_docs),
                                                  ids, group, keep))
            self.train[category] = train_docs
            self.validation[category] = validation_docs
        self._write_cache_index()

    def _encode_document(self, text, eos_token_id):
        """Belge için ``(token_ids, keep)`` üretir.

        Sohbet verisi yapısal ayrıştırıcıdan geçirilir; ayrıştırılamıyorsa
        sessizce düz metne düşülmez, belge reddedilir.
        """
        ids, keep = document_token_labels(text, self._tokenizer, eos_token_id)
        if len(ids) != len(keep):
            raise DatasetConfigurationError(
                "Loss maskesi token sayısıyla uyuşmuyor")
        return ids, keep

    def _write_one(self, category, split, index, ids, group="", keep=None):
        if array("i").itemsize != 4:
            raise RuntimeError("Native signed integer array is not 32-bit on this platform")
        if keep is None:
            keep = [True] * len(ids)
        if len(keep) != len(ids):
            raise ValueError("keep mask must align with token ids")
        safe_category = "".join(ch if ch.isalnum() else "_" for ch in category)
        safe_category += "_" + hashlib.sha256(category.encode("utf-8")).hexdigest()[:10]
        base = self.cache_root / f"{safe_category}_{split}_{index:07d}"
        path = base.with_suffix(".i32")
        mask_path = base.with_suffix(".i8")
        values = array("i", ids)
        mask_values = array("b", [1 if flag else 0 for flag in keep])
        for target, data in ((path, values), (mask_path, mask_values)):
            temporary_path = target.with_suffix(target.suffix + ".tmp")
            with temporary_path.open("wb") as handle:
                data.tofile(handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, target)
        return TokenDocument(category, path, len(ids), group, mask_path)

    @classmethod
    def from_json(cls, path, tokenizer, seq_len, **kwargs):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid dataset JSON: {error}") from error
        categories = data.get("categories") if isinstance(data, dict) else None
        if not isinstance(categories, dict):
            raise ValueError("Dataset JSON must contain a 'categories' object")
        kwargs.setdefault("manifest_dir", path.resolve().parent)
        return cls(categories, tokenizer, seq_len, **kwargs)

    @staticmethod
    def _sample_doc(documents, rng):
        weights = [max(1, doc.token_count - 1) for doc in documents]
        return rng.choices(documents, weights=weights, k=1)[0]

    def _sample_window(self, documents, rng, end_at_boundary=False, with_mask=False):
        """Return ``seq_len + 1`` tokens from the same split.

        Documents shorter than the context are concatenated with other
        documents from the same category and split until a full window exists.
        This keeps validation documents out of training and avoids padding with
        a token the model was never trained to treat as padding.

        ``end_at_boundary=True`` pencerenin son tokenını belge sonuna (yani
        EOS'a) hizalar. Causal hedef kaymasında bu token ``y``'nin son elemanı
        olur; model böylece "cevap bitti" davranışını öğrenebilir. K1/K2'de
        rastgele pencerelerin yalnızca %0,50'si EOS ile bitiyordu.
        """
        needed = self.seq_len + 1
        document = self._sample_doc(documents, rng)
        ids = document.tokens()
        mask = document.masks() if with_mask else None

        def cut(start):
            window = ids[start:start + needed].clone()
            if not with_mask:
                return window
            return window, mask[start:start + needed].clone()

        if document.token_count >= needed:
            start = (document.token_count - needed if end_at_boundary else
                     rng.randrange(0, document.token_count - self.seq_len))
            return cut(start)

        parts = [ids]
        masks = [mask] if with_mask else None
        total = document.token_count
        additions = 0
        while total < needed:
            extra = self._sample_doc(documents, rng)
            parts.append(extra.tokens())
            if with_mask:
                masks.append(extra.masks())
            total += extra.token_count
            additions += 1
            if additions > 10000:
                raise ValueError(
                    "Category split does not contain enough tokens for seq_len"
                )
        combined = torch.cat(parts)
        if with_mask:
            mask = torch.cat(masks)
        if end_at_boundary:
            start = combined.numel() - needed
        else:
            start = rng.randrange(0, combined.numel() - self.seq_len)
        window = combined[start:start + needed].clone()
        if not with_mask:
            return window
        return window, mask[start:start + needed].clone()

    def _sample_core(self, split: str, batch_size: int, device, category_weights=None,
                     pin_memory=True, eos_boundary_fraction=None):
        """Ortak örnekleme: ``(batch, mask_batch)``; ikisi de ``seq_len + 1``."""
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if split not in {"train", "validation"}:
            raise ValueError("split must be 'train' or 'validation'")
        pools = self.train if split == "train" else self.validation
        available = {name: docs for name, docs in pools.items() if docs}
        if not available:
            raise ValueError(f"No usable {split} documents. Add at least two documents per category.")
        names = list(available)
        if category_weights is None:
            weights = [1.0] * len(names)
        else:
            unknown = set(category_weights) - set(pools)
            if unknown:
                raise ValueError(f"Unknown category weight keys: {sorted(unknown)}")
            raw_weights = {name: float(value) for name, value in category_weights.items()}
            if any(not math.isfinite(value) for value in raw_weights.values()):
                raise ValueError("Category weights must be finite numbers")
            if any(value < 0 for value in raw_weights.values()):
                raise ValueError("Category weights cannot be negative")
            # Omitted categories receive zero weight; pass None for uniform sampling.
            weights = [raw_weights.get(name, 0.0) for name in names]
        if not any(weights):
            raise ValueError("At least one available category must have a positive sampling weight")

        # Validation doğal dağılımı korur: çok kategorili ağırlık yalnızca
        # eğitimde geçerlidir. Kategori bazlı değerlendirme tek anahtar geçirir.
        if split == "validation" and category_weights is not None:
            positive = [name for name, weight in zip(names, weights) if weight > 0]
            if len(positive) > 1:
                raise ValueError(
                    "Validation sampling must keep the natural category distribution; "
                    "pass category_weights=None, or a single category for per-category "
                    "evaluation."
                )

        rows = []
        masks = []
        # Doğrulama dağılımı değişmez: EOS-sonu örnekleme yalnızca eğitimde.
        boundary_fraction = 0.0
        if split == "train" and eos_boundary_fraction:
            boundary_fraction = min(max(float(eos_boundary_fraction), 0.0), 1.0)
        for _ in range(batch_size):
            rng = self.train_rng if split == "train" else self.validation_rng
            category = rng.choices(names, weights=weights, k=1)[0]
            boundary = boundary_fraction > 0.0 and rng.random() < boundary_fraction
            window, window_mask = self._sample_window(available[category], rng,
                                                      end_at_boundary=boundary,
                                                      with_mask=True)
            rows.append(window)
            masks.append(window_mask)
            if split == "train":
                self.train_category_counts[category] += 1
                if boundary:
                    self.train_boundary_windows += 1
        batch = torch.stack(rows)
        mask_batch = torch.stack(masks).bool()
        if device.type == "cuda" and pin_memory:
            batch = batch.pin_memory()
            mask_batch = mask_batch.pin_memory()
        return batch, mask_batch

    def sample_batch(self, split: str, batch_size: int, device, category_weights=None,
                     pin_memory=True, eos_boundary_fraction=None):
        """``(x, y)`` döndürür; maskeyi kullanmayan çağrılar için korunur."""
        batch, _ = self._sample_core(split, batch_size, device, category_weights,
                                     pin_memory, eos_boundary_fraction)
        return (batch[:, :-1].long().to(device, non_blocking=True),
                batch[:, 1:].long().to(device, non_blocking=True))

    def sample_batch_masked(self, split: str, batch_size: int, device, category_weights=None,
                            pin_memory=True, eos_boundary_fraction=None):
        """``(x, y, valid_mask)`` döndürür.

        ``valid_mask`` hedef ``y`` ile **aynı kaydırılmış** konumları gösterir:
        pencere ``seq_len + 1`` token alır, ``x = tokens[:-1]``,
        ``y = tokens[1:]``, ``valid_mask = mask[1:]``. Böylece maske ile hedef
        her zaman aynı pozisyona düşer.
        """
        batch, mask_batch = self._sample_core(split, batch_size, device, category_weights,
                                              pin_memory, eos_boundary_fraction)
        return (batch[:, :-1].long().to(device, non_blocking=True),
                batch[:, 1:].long().to(device, non_blocking=True),
                mask_batch[:, 1:].to(device, non_blocking=True))

    # ------------------------------------------------------------------
    # Sabit validation pencereleri
    # ------------------------------------------------------------------

    def validation_windows(self, count: int, batch_size: int = 1, category: str | None = None,
                           with_mask: bool = False):
        """Her değerlendirmede aynı kalan validation pencerelerini üretir.

        Tohum ``seed + 1`` ile bağımsız bir RNG kullanır; eğitim RNG'sinden ve
        daha önce yapılan örneklemelerden etkilenmez. Sonuçlar önbelleklenir.

        ``with_mask=True`` ise her pencere ``(tokens, mask)`` çifti olur; maske
        pencereyle birebir hizalıdır ve eğitimdekiyle aynı kurallarla üretilir.
        """
        if not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        key = (count, batch_size, category, with_mask)
        if key in self._validation_window_cache:
            return list(self._validation_window_cache[key])
        plan = self.validation_plan(count, category)
        rng = random.Random(self.seed + 1)
        windows = []
        for name in plan:
            rows = []
            masks = []
            for _ in range(batch_size):
                if with_mask:
                    window, window_mask = self._sample_window(
                        self.validation[name], rng, with_mask=True)
                    rows.append(window)
                    masks.append(window_mask)
                else:
                    rows.append(self._sample_window(self.validation[name], rng))
            windows.append((torch.stack(rows), torch.stack(masks).bool())
                           if with_mask else torch.stack(rows))
        self._validation_window_cache[key] = windows
        return list(windows)

    def validation_batches(self, count: int, batch_size: int = 1, category: str | None = None):
        """Validation için ``(x, y, valid_mask)`` üçlüleri üretir.

        Eğitimdeki kaydırma ile aynıdır: ``seq_len + 1`` token alınır,
        ``x = tokens[:-1]``, ``y = tokens[1:]``, ``valid_mask = mask[1:]``.
        """
        batches = []
        for window, mask in self.validation_windows(count, batch_size, category,
                                                    with_mask=True):
            batches.append((window[:, :-1].long(), window[:, 1:].long(), mask[:, 1:]))
        return batches

    def validation_plan(self, count: int, category: str | None = None) -> list[str]:
        """Sabit validation pencerelerinin kategori sırası (ölçüm/denetim için)."""
        if not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer")
        if category is not None:
            if not self.validation.get(category):
                raise ValueError(f"No validation documents for category '{category}'")
            return [category] * count
        names = [name for name, docs in self.validation.items() if docs]
        if not names:
            raise ValueError("No usable validation documents")
        rng = random.Random(self.seed + 1)
        return [names[0] if len(names) == 1 else rng.choices(names, k=1)[0]
                for _ in range(count)]

    def clear_validation_windows(self):
        self._validation_window_cache.clear()

    def reset_sampling_counts(self):
        self.train_category_counts.clear()
        self.train_boundary_windows = 0

    def sampling_summary(self):
        total = sum(self.train_category_counts.values())
        return {
            "total_sequences": total,
            "counts": dict(self.train_category_counts),
            "shares": {name: round(count / total, 6) if total else 0.0
                       for name, count in self.train_category_counts.items()},
        }

    def summary(self):
        def count(split):
            pools = self.train if split == "train" else self.validation
            return {name: len(docs) for name, docs in pools.items()}

        def tokens(split):
            pools = self.train if split == "train" else self.validation
            return {name: sum(doc.token_count for doc in docs) for name, docs in pools.items()}

        return {"source_count": self.source_count, "duplicate_sources": self.duplicate_sources,
                "cache_id": self.cache_id, "cache_version": TOKEN_CACHE_VERSION,
                "cache_metadata_status": self.cache_metadata_status,
                "cache_index": self.cache_index_status,
                "stale_cache_files_discarded": self.stale_cache_files_discarded,
                "tokenizer_fingerprint": self.tokenizer_fingerprint,
                "train_documents": count("train"), "validation_documents": count("validation"),
                "train_tokens": tokens("train"), "validation_tokens": tokens("validation"),
                "categories_without_validation": [name for name, docs in self.validation.items()
                                                  if not docs],
                "invalid_documents": self.invalid_documents, "too_short_documents": self.short_documents,
                "token_cache": str(self.cache_root)}
