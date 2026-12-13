"""Optional GLiNER safety net for person names that slip past the model and deterministic guard.

Off by default (wired into ``guard_outbound`` behind ``enable_gliner_guard=False``).
Runs ``urchade/gliner_multi_pii-v1`` over the outgoing masked text in overlapping windows
(to avoid DeBERTa's 384-token truncation on long documents) and masks any confident
``person`` span that is not a placeholder, non-person context, honorific, or institution.
"""
from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .names import COMMON_LOWERCASE_AMBIGUOUS, PERSON_STOPWORDS, fold
from .parser import PLACEHOLDER_RE

DEFAULT_GLINER_MODEL = "urchade/gliner_multi_pii-v1"
DEFAULT_GLINER_THRESHOLD = 0.50

_WINDOW_CHARS = 800
_WINDOW_OVERLAP = 120

_LEADING_HONORIFIC_RE = re.compile(
    r"^(?:(?:el|la)\s+)?(?:sr\.?\s+d\.?|sra\.?\s+d[nñ]a\.?|sr\.?|sra\.?|srta\.?|"
    r"d\.?|d[nñ]a\.?|d\.ª|don|do[nñ]a|dr\.?|dra\.?|prof\.?ª?|mr\.?|mrs\.?|ms\.?|mx\.?|"
    r"lcdo\.?|lcda\.?|lda\.?|ldo\.?)\s+",
    re.IGNORECASE,
)

# Reject spans that clearly name institutions, streets, companies, or generic legal roles.
_NON_PERSON_SPAN_RE = re.compile(
    r"\b(?:juzgado|tribunal|audiencia|fiscal[ií]a|ayuntamiento|ministerio|conselleria|"
    r"agencia\s+tributaria|seguridad\s+social|tesorer[ií]a|registro|notar[ií]a|colegio|"
    r"hospital|cl[ií]nica|centro\s+de\s+salud|universidad|instituto|ceip|smac|sepe|aeat|"
    r"tgss|fogasa|hmrc|irs|comisar[ií]a|subdelegaci[oó]n|calle|avenida|avda|plaza|paseo|"
    r"camino|ronda|pol[ií]gono|urbanizaci[oó]n|edificio|banco|caja|bbva|santander|"
    r"caixabank|sabadell|kutxabank|bankinter|abanca|unicaja|ibercaja|"
    r"sociedad\s+limitada|sociedad\s+an[oó]nima|abogados|asesor[ií]a|gestor[ií]a|"
    r"s\.?\s*l\.?(?:\s*u\.?|\s*p\.?)?|s\.?\s*a\.?|c\.?\s*b\.?|ltd|llc|inc|corp|gmbh)\b",
    re.IGNORECASE,
)

# Reject spans preceded by street/institution prefixes.
_NON_PERSON_PREFIX_RE = re.compile(
    r"(?:^|[\s(\[«\"'])(?:Calle|C/|Avda\.?|Avenida|Plaza|Pl\.|Paseo|Ronda|Camino|"
    r"Carretera|Hospital|Cl[ií]nica|Colegio|Instituto|Universidad|Iglesia|Parroquia|"
    r"Virgen|Santa|San|Santo|Teatro|Museo|Hotel|Edificio|Torre|Barrio|Estaci[oó]n|"
    r"Paraje|Cortijo|Lugar)\s+(?:de(?:l|\s+la|\s+los|\s+las)?\s+)?$",
    re.IGNORECASE,
)

_COMPANY_SUFFIX_RE = re.compile(
    r"^\s*(?:,\s*)?(?:S\.?\s*L\.?(?:\s*U\.?|\s*P\.?)?|S\.?\s*A\.?(?:\s*U\.?)?|S\.?\s*C\.?|"
    r"C\.?\s*B\.?|Ltd\.?|LLC|Inc\.?|Corp\.?|GmbH)\b",
    re.IGNORECASE,
)

_MODEL_CACHE: dict[str, Any] = {}

GlinerPredictor = Callable[[str, list[str], float], list[dict[str, Any]]]


def _resolve_local_snapshot(model_name: str) -> str | None:
    """Return a cached Hugging Face snapshot directory for ``model_name`` if present on disk."""
    p = Path(model_name)
    if p.is_dir():
        return str(p)
    hub_dir = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    repo_dir = hub_dir / f"models--{model_name.replace('/', '--')}" / "snapshots"
    if repo_dir.is_dir():
        snaps = sorted(d for d in repo_dir.iterdir() if d.is_dir())
        if snaps:
            return str(snaps[-1])
    return None


def load_gliner_model(model_name: str = DEFAULT_GLINER_MODEL) -> Any:
    """Lazy-load and cache a GLiNER model (preferring an existing local HF cache snapshot)."""
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    try:
        from gliner import GLiNER  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "GLiNER safety net requested (`enable_gliner_guard=True`) but `gliner` is not installed."
        ) from exc

    local_snap = _resolve_local_snapshot(model_name)
    if local_snap is not None:
        model = GLiNER.from_pretrained(local_snap, local_files_only=True)
    else:
        model = GLiNER.from_pretrained(model_name)
    _MODEL_CACHE[model_name] = model
    return model


def _iter_windows(text: str, max_chars: int = _WINDOW_CHARS, overlap: int = _WINDOW_OVERLAP) -> list[tuple[int, int]]:
    """Split ``text`` into overlapping character windows on whitespace boundaries."""
    n = len(text)
    if n <= max_chars:
        return [(0, n)]
    windows: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            split = text.rfind("\n", start + max_chars // 2, end)
            if split == -1:
                split = text.rfind(" ", start + max_chars // 2, end)
            if split > start:
                end = split
        windows.append((start, end))
        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        ws = text.find(" ", next_start, end)
        if ws != -1 and ws + 1 < end:
            next_start = ws + 1
        start = next_start
    return windows


def predict_gliner_person_spans(
    text: str,
    *,
    threshold: float = DEFAULT_GLINER_THRESHOLD,
    model_name: str = DEFAULT_GLINER_MODEL,
    predictor: GlinerPredictor | None = None,
) -> list[dict[str, Any]]:
    """Run GLiNER (with windowing) and return merged ``{start, end, text, score}`` person spans."""
    if not text.strip():
        return []

    if predictor is None:
        model = load_gliner_model(model_name)

        def _predict(chunk: str, labels: list[str], thr: float) -> list[dict[str, Any]]:
            return model.predict_entities(chunk, labels, threshold=thr)

        predictor = _predict

    raw_spans: list[dict[str, Any]] = []
    for win_start, win_end in _iter_windows(text):
        chunk = text[win_start:win_end]
        if not chunk.strip():
            continue
        preds = predictor(chunk, ["person"], threshold)
        for ent in preds:
            s = int(ent["start"]) + win_start
            e = int(ent["end"]) + win_start
            score = float(ent.get("score", 1.0))
            if score < threshold or s < 0 or e <= s or e > len(text):
                continue
            raw_spans.append({"start": s, "end": e, "text": text[s:e], "score": score})

    if not raw_spans:
        return []

    # Merge overlapping spans from adjacent windows, keeping the highest-scoring span.
    raw_spans.sort(key=lambda x: (-x["score"], x["start"], -(x["end"] - x["start"])))
    kept: list[dict[str, Any]] = []
    for cand in raw_spans:
        if any(not (cand["end"] <= k["start"] or cand["start"] >= k["end"]) for k in kept):
            continue
        kept.append(cand)
    kept.sort(key=lambda x: x["start"])
    return kept


def find_gliner_person_hits(
    anonymized: str,
    *,
    protected_spans: set[tuple[int, int]],
    threshold: float = DEFAULT_GLINER_THRESHOLD,
    model_name: str = DEFAULT_GLINER_MODEL,
    predictor: GlinerPredictor | None = None,
) -> list[tuple[int, int, str, str]]:
    """Return filtered ``(start, end, 'PERSON', raw)`` hits from GLiNER on ``anonymized``."""
    placeholder_spans = [m.span() for m in PLACEHOLDER_RE.finditer(anonymized)]
    candidates = predict_gliner_person_spans(
        anonymized,
        threshold=threshold,
        model_name=model_name,
        predictor=predictor,
    )

    hits: list[tuple[int, int, str, str]] = []
    for cand in candidates:
        start, end = cand["start"], cand["end"]
        raw = anonymized[start:end]

        # Trim surrounding punctuation/whitespace
        stripped = raw.strip(" \t\r\n,;:.!?()[]{}\"'«»-")
        if not stripped:
            continue
        offset = raw.find(stripped)
        start += offset
        end = start + len(stripped)
        raw = stripped

        # Strip leading honorific (e.g. "Sr. García" -> "García")
        hon = _LEADING_HONORIFIC_RE.match(raw)
        if hon:
            start += hon.end()
            raw = raw[hon.end():].strip()
            if not raw:
                continue

        # Never touch placeholders or brackets
        if "[" in raw or "]" in raw:
            continue
        if any(not (end <= ps or start >= pe) for ps, pe in placeholder_spans):
            continue
        # Never touch non-person context spans
        if any(not (end <= ps or start >= pe) for ps, pe in protected_spans):
            continue
        # Require at least 3 chars and at least one uppercase letter
        if len(raw) < 3 or not any(c.isupper() for c in raw):
            continue
        # Reject pure digits / symbols
        if not any(c.isalpha() for c in raw):
            continue

        folded = fold(raw)
        words = [w for w in re.findall(r"[a-z]+", folded) if w]
        if not words or all(w in PERSON_STOPWORDS for w in words):
            continue
        if len(words) == 1 and words[0] in COMMON_LOWERCASE_AMBIGUOUS:
            continue
        if _NON_PERSON_SPAN_RE.search(raw):
            continue
        if _NON_PERSON_PREFIX_RE.search(anonymized[max(0, start - 40) : start]):
            continue
        if _COMPANY_SUFFIX_RE.match(anonymized[end:]):
            continue

        hits.append((start, end, "PERSON", raw))

    return hits
