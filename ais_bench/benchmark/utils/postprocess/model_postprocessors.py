import re
from functools import lru_cache

from ais_bench.benchmark.registry import TEXT_POSTPROCESSORS
from ais_bench.benchmark.utils.logging import AISLogger

logger = AISLogger()

# Reasoning tag pairs handled without any configuration.
# Keep this list limited to formats whose historical scores are expected to
# change; everything else must be opted in through ``think_tag_pairs``, so a
# model that used to leak its reasoning section keeps the same behavior.
#   <think>...</think>              Qwen3 / DeepSeek-R1 distill / GLM-4.5 /
#                                   MiniMax-M2 / Step-3 / Olmo3 / PLaMo3
#   [THINK]...[/THINK]              Mistral Magistral
# Seed-OSS (<seed:think>) and other formats are supported via ``think_tag_pairs``.
# Unknown think-like tags left in the text trigger a warning, so a new format
# shows up in the first run instead of silently producing a wrong score.
DEFAULT_THINK_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("[THINK]", "[/THINK]"),
)

# Matches a think-like tag left in the text, e.g. "</think>" or "[THINK]".
# Only used to warn about formats that are not handled yet.
_RESIDUAL_THINK_TAG_PATTERN = re.compile(
    r"[<\[]\s*/?\s*[A-Za-z0-9_.:|/-]*think[A-Za-z0-9_.:|/-]*\s*[>\]]",
    re.IGNORECASE,
)

# Remembers the tags already reported, so a broken dataset logs once instead of
# once per sample. Clear it in tests that assert on the warning.
_WARNED_TAGS: set[str] = set()


@lru_cache(maxsize=128)
def _token_pattern(token: str, case_sensitive: bool) -> re.Pattern:
    """Compile ``token`` as a literal, never as a regular expression."""
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(re.escape(token), flags)


@lru_cache(maxsize=128)
def _section_pattern(start: str, end: str, case_sensitive: bool) -> re.Pattern:
    """Compile the non-greedy regex removing one reasoning section."""
    flags = re.DOTALL if case_sensitive else re.DOTALL | re.IGNORECASE
    return re.compile(rf"{re.escape(start)}.*?{re.escape(end)}", flags)


def _check_token(token: str, name: str) -> str:
    """Validate a token before it is compiled as a literal pattern.

    The type check must come first: coercing with ``str`` would turn ``None``
    into the literal ``"None"`` and silently match real answer text.
    """
    if not isinstance(token, str) or not token:
        raise ValueError(
            f"{name} must be a non-empty string, got {type(token).__name__}"
        )
    return token


def _resolve_tag_pairs(
    think_start_token: str | None,
    think_end_token: str | None,
    think_tag_pairs: list[tuple[str, str]] | None,
) -> tuple[tuple[str, str], ...]:
    if think_tag_pairs is not None:
        if not think_tag_pairs:
            raise ValueError(
                "think_tag_pairs must contain at least one (start, end) pair"
            )
        pairs = []
        for pair in think_tag_pairs:
            # Reject anything that is not a 2-element sequence before touching
            # its items: a bare int would otherwise raise TypeError from len().
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(
                    "each item of think_tag_pairs must be a (start, end) pair"
                )
            start, end = pair
            pairs.append(
                (
                    _check_token(start, "think_tag_pairs start token"),
                    _check_token(end, "think_tag_pairs end token"),
                )
            )
        return tuple(pairs)
    if think_start_token is not None and think_end_token is not None:
        return (
            (
                _check_token(think_start_token, "think_start_token"),
                _check_token(think_end_token, "think_end_token"),
            ),
        )
    # Historically the missing side silently fell back to the <think> defaults,
    # so a config that overrides only one token keeps working.
    if think_start_token is not None:
        return (
            (
                _check_token(think_start_token, "think_start_token"),
                DEFAULT_THINK_TAG_PAIRS[0][1],
            ),
        )
    if think_end_token is not None:
        return (
            (
                DEFAULT_THINK_TAG_PAIRS[0][0],
                _check_token(think_end_token, "think_end_token"),
            ),
        )
    return DEFAULT_THINK_TAG_PAIRS


def _strip_reasoning_sections(
    text: str,
    pairs: tuple[tuple[str, str], ...],
    case_sensitive: bool,
    strip_unclosed: bool,
) -> str:
    starts = [_token_pattern(start, case_sensitive) for start, _ in pairs]
    if not any(pattern.search(text) for pattern in starts):
        # A dangling end tag only means "the output starts inside the reasoning
        # section" when no start tag of any supported format is present.
        last_end = -1
        for _, end in pairs:
            for match in _token_pattern(end, case_sensitive).finditer(text):
                last_end = max(last_end, match.end())
        if last_end != -1:
            return text[last_end:]

    # Two passes: remove every complete section of every supported format
    # first, then look at what is left. Doing both inside one loop makes the
    # result depend on the order of ``pairs`` -- a single-format sweep that runs
    # while another format's complete section is still in front cannot see the
    # unclosed tag it uncovers.
    for start, end in pairs:
        text = _section_pattern(start, end, case_sensitive).sub("", text)

    if not strip_unclosed:
        return text

    # The output was cut before the end tag, so everything from the earliest
    # start tag on is reasoning and no answer is left to extract. A tag in the
    # middle of the text is a literal occurrence, keep it.
    first_start = -1
    for start, _ in pairs:
        match = _token_pattern(start, case_sensitive).search(text)
        if match is not None and (first_start == -1 or match.start() < first_start):
            first_start = match.start()
    if first_start != -1 and not text[:first_start].strip():
        return text[:first_start]
    return text


def _warn_residual_think_tag(
    text: str, pairs: tuple[tuple[str, str], ...], case_sensitive: bool
) -> None:
    known = [token for pair in pairs for token in pair]
    for match in _RESIDUAL_THINK_TAG_PATTERN.finditer(text):
        tag = match.group(0)
        if any(_token_pattern(token, case_sensitive).fullmatch(tag) for token in known):
            continue
        # Opening and closing tags of the same format share one report.
        name = tag.strip("<>[]/ \t\n").lower()
        if name in _WARNED_TAGS:
            continue
        _WARNED_TAGS.add(name)
        logger.warning(
            "extract_non_reasoning_content: unrecognized reasoning tag %r left in "
            "the text, pass think_tag_pairs to handle this model's format",
            tag,
        )
        return


@TEXT_POSTPROCESSORS.register_module('keep-reasoning-content')
def keep_reasoning_content(
    text: str | list,
) -> str | list:
    """Same processing as ``extract_non_reasoning_content`` but preserves
    ``<think>`` / ``</think>`` tags so downstream format-checking (e.g.
    ``format_reward`` in geometry3k) can still verify tag presence.

    This is a pass-through function — it returns the text unchanged.
    Use it in model configs where the evaluator needs to see the full
    model output including reasoning tags.
    """
    if isinstance(text, list):
        return [_keep_single(item) for item in text]
    return _keep_single(text)


def _keep_single(item: str) -> str:
    """Return item unchanged (pass-through)."""
    if not isinstance(item, str):
        return item
    return item


@TEXT_POSTPROCESSORS.register_module('extract-non-reasoning-content')
def extract_non_reasoning_content(
    text: str | list,
    think_start_token: str | None = None,
    think_end_token: str | None = None,
    think_tag_pairs: list[tuple[str, str]] | None = None,
    case_sensitive: bool = True,
    strip_unclosed_reasoning: bool = False,
) -> str | list:
    """Extract content outside of the reasoning tags from model output.

    Several reasoning formats are recognized by default, see
    ``DEFAULT_THINK_TAG_PAIRS``. Other formats can be handled either with
    ``think_tag_pairs`` (several pairs at once) or with
    ``think_start_token``/``think_end_token`` (a single pair).

    When only the end token is present, the content after it is returned.
    When the end token is missing (the output was truncated inside the
    reasoning section), the text is returned unchanged unless
    ``strip_unclosed_reasoning`` is enabled, which drops the reasoning section
    so that no answer is extracted from it. A tag that appears in the middle
    of the text is treated as literal content and kept.

    Nested reasoning tags are not supported: only the innermost section is
    removed.

    Args:
        text (str | list): Input text, or a list of texts.
        think_start_token (str, optional): Start token of a single reasoning
            format. When only one side is given, the other side keeps the
            historical ``<think>`` / ``</think>`` default.
        think_end_token (str, optional): End token of the same format.
        think_tag_pairs (list[tuple[str, str]], optional): Reasoning tag pairs
            to use instead of ``DEFAULT_THINK_TAG_PAIRS``.
        case_sensitive (bool): Match tags case-sensitively. Defaults to True.
        strip_unclosed_reasoning (bool): Drop the content from an unmatched
            start token to the end of the output. Defaults to False, which
            keeps the historical behavior of returning the text unchanged.

    Returns:
        str: Processed text after removing reasoning sections.

    Examples:
        >>> text = "Start<think>reasoning here</think> End"
        >>> extract_non_reasoning_content(text)
        'Start End'

        >>> text = "Start[THINK]reasoning here[/THINK] End"
        >>> extract_non_reasoning_content(text)
        'Start End'

        >>> extract_non_reasoning_content("Test</think> Result")
        'Result'

        >>> extract_non_reasoning_content(["A<think>x</think>B", "Test</think> R"])
        ['AB', 'R']
    """
    pairs = _resolve_tag_pairs(think_start_token, think_end_token, think_tag_pairs)
    logger.debug(
        f"extract_non_reasoning_content: tag_pairs={pairs}, "
        f"case_sensitive={case_sensitive}, "
        f"strip_unclosed_reasoning={strip_unclosed_reasoning}"
    )

    def _process_single(item: str):
        # Keep historical behavior for non-string input.
        if not isinstance(item, str):
            return item
        non_reasoning_content = _strip_reasoning_sections(
            item, pairs, case_sensitive, strip_unclosed_reasoning
        ).strip()
        _warn_residual_think_tag(non_reasoning_content, pairs, case_sensitive)
        logger.debug(
            f"extract_non_reasoning_content: removed reasoning sections -> length={len(non_reasoning_content)}"
        )
        return non_reasoning_content

    if isinstance(text, list):
        logger.debug(
            f"extract_non_reasoning_content: processing list of {len(text)} item(s)"
        )
        return [_process_single(item) for item in text]

    logger.debug("extract_non_reasoning_content: processing single item")
    return _process_single(text)


@TEXT_POSTPROCESSORS.register_module('extract-non-reasoning-content-raw')
def extract_non_reasoning_content_raw(
    text: str | list,
    think_start_token: str | None = None,
    think_end_token: str | None = None,
    think_tag_pairs: list[tuple[str, str]] | None = None,
    case_sensitive: bool = True,
    strip_unclosed_reasoning: bool = False,
) -> str | list:
    """Extract content after the last reasoning tag from text, preserving whitespace.

    Same as ``extract_non_reasoning_content`` but does **not** call ``.strip()``
    on the result. Leading and trailing whitespace (e.g. ``\\n\\n``) from the
    original model output is kept intact.

    This is important for benchmarks like IFBench where whitespace-sensitive
    instruction checkers (e.g. ``format:no_whitespace``, ``format:line_indent``)
    must see the raw model output.

    Args:
        text (str | list): Input text, or a list of texts.
        think_start_token (str, optional): Start token of a single reasoning
            format. When only one side is given, the other side keeps the
            historical ``<think>`` / ``</think>`` default.
        think_end_token (str, optional): End token of the same format.
        think_tag_pairs (list[tuple[str, str]], optional): Reasoning tag pairs
            to use instead of ``DEFAULT_THINK_TAG_PAIRS``.
        case_sensitive (bool): Match tags case-sensitively. Defaults to True.
        strip_unclosed_reasoning (bool): Drop the content from an unmatched
            start token to the end of the output. Defaults to False, which
            keeps the historical behavior of returning the text unchanged.

    Returns:
        str: Processed text with reasoning sections removed, but original
        surrounding whitespace preserved.
    """
    pairs = _resolve_tag_pairs(think_start_token, think_end_token, think_tag_pairs)
    logger.debug(
        f"extract_non_reasoning_content_raw: "
        f"tag_pairs={pairs}, case_sensitive={case_sensitive}, "
        f"strip_unclosed_reasoning={strip_unclosed_reasoning}"
    )

    def _process_single(item: str):
        if not isinstance(item, str):
            return item
        non_reasoning_content = _strip_reasoning_sections(
            item, pairs, case_sensitive, strip_unclosed_reasoning
        )
        _warn_residual_think_tag(non_reasoning_content, pairs, case_sensitive)
        logger.debug(
            f"extract_non_reasoning_content_raw: "
            f"removed reasoning sections -> length={len(non_reasoning_content)}"
        )
        return non_reasoning_content

    if isinstance(text, list):
        logger.debug(
            f"extract_non_reasoning_content_raw: "
            f"processing list of {len(text)} item(s)"
        )
        return [_process_single(item) for item in text]

    logger.debug("extract_non_reasoning_content_raw: processing single item")
    return _process_single(text)
