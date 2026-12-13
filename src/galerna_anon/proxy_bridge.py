"""Re-exports the vendored deterministic masking modules from ``galerna_anon.masking``."""
from __future__ import annotations

from .masking.deanonymizer import DeanonymizeResult, deanonymize
from .masking.gliner_guard import (
    DEFAULT_GLINER_MODEL,
    DEFAULT_GLINER_THRESHOLD,
    _resolve_local_snapshot,
    find_gliner_person_hits,
    load_gliner_model,
)
from .masking.grounding import prepare_proxy_output
from .masking.name_variants import (
    cross_lingual_diminutive_matches,
    expand_given_abbreviations,
    extended_person_nicknames,
    find_abbreviated_person_hits,
    find_person_initial_hits,
    person_initials,
)
from .masking.names import (
    COMMON_LOWERCASE_AMBIGUOUS,
    PERSON_STOPWORDS,
    extract_given_names,
    fold,
    is_productive_diminutive,
    name_words,
    person_nicknames,
)
from .masking.outbound_guard import (
    OutboundDecision,
    _non_person_context_spans,
    guard_outbound,
)
from .masking.parser import (
    ANY_PLACEHOLDER_RE,
    PLACEHOLDER_RE,
    ParsedProxyOutput,
    extract_placeholders,
    format_proxy_output,
    is_valid_placeholder,
    parse_proxy_output,
)
from .masking.prompts import (
    ENTITY_TYPES,
    PRIVACY_PROXY_SYSTEM_PROMPT,
    build_messages,
    canonical_proxy_type,
    normalize_entity_type,
)
from .masking.validators import (
    EMAIL_RE,
    PHONE_RE,
    compact,
    scan_structured_ids,
)

__all__ = [
    "ANY_PLACEHOLDER_RE",
    "COMMON_LOWERCASE_AMBIGUOUS",
    "DEFAULT_GLINER_MODEL",
    "DEFAULT_GLINER_THRESHOLD",
    "DeanonymizeResult",
    "EMAIL_RE",
    "ENTITY_TYPES",
    "OutboundDecision",
    "PERSON_STOPWORDS",
    "PHONE_RE",
    "PLACEHOLDER_RE",
    "PRIVACY_PROXY_SYSTEM_PROMPT",
    "ParsedProxyOutput",
    "_non_person_context_spans",
    "_resolve_local_snapshot",
    "build_messages",
    "canonical_proxy_type",
    "compact",
    "cross_lingual_diminutive_matches",
    "deanonymize",
    "expand_given_abbreviations",
    "extended_person_nicknames",
    "extract_given_names",
    "extract_placeholders",
    "find_abbreviated_person_hits",
    "find_gliner_person_hits",
    "find_person_initial_hits",
    "fold",
    "format_proxy_output",
    "guard_outbound",
    "is_productive_diminutive",
    "is_valid_placeholder",
    "load_gliner_model",
    "name_words",
    "normalize_entity_type",
    "parse_proxy_output",
    "person_initials",
    "person_nicknames",
    "prepare_proxy_output",
    "scan_structured_ids",
]
