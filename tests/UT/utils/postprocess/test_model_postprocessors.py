import pytest

from ais_bench.benchmark.utils.postprocess import model_postprocessors as mp


@pytest.mark.parametrize(
    "text, expected",
    [
        ("This is a test.</think> How are you?", "How are you?"),
        ("Start<think>reasoning here</think> End", "Start End"),
        ("Plain text", "Plain text"),
        ("A<think>x</think>B<think>y</think>C", "ABC"),
        # Mistral Magistral.
        ("Start[THINK]reasoning here[/THINK] End", "Start End"),
        ("[THINK]only reasoning[/THINK]", ""),
        # Tags are matched case-sensitively by default, i.e. the historical
        # behavior is unchanged for every model except Mistral Magistral.
        ("A<Think>r</Think>B", "A<Think>r</Think>B"),
        # Magistral emits the uppercase special token; the lowercase form is
        # plain text and must not change the historical output.
        ("a[think]b[/think]c", "a[think]b[/think]c"),
        ("<think>r</think>answer", "answer"),
    ],
)
def test_extract_non_reasoning_content_formats(text, expected):
    assert mp.extract_non_reasoning_content(text) == expected


def test_extract_non_reasoning_content_opt_in_formats():
    """Seed-OSS and case variants are opt-in, so historical scores stay put."""
    assert (
        mp.extract_non_reasoning_content(
            "Q<seed:think>r</seed:think>A",
            think_tag_pairs=[("<seed:think>", "</seed:think>")],
        )
        == "QA"
    )
    assert (
        mp.extract_non_reasoning_content("A<Think>r</Think>B", case_sensitive=False)
        == "AB"
    )


def test_extract_non_reasoning_content_bracket_tokens_are_literal():
    """Regression: [THINK] used to be compiled as a regex character class."""
    text = "[THINK]reasoning 669[/THINK]\n\\boxed{669}"
    assert mp.extract_non_reasoning_content(text) == "\\boxed{669}"


def test_extract_non_reasoning_content_list_input():
    inputs = [
        "Start<think>reasoning</think> End",
        "Test</think> Result",
    ]
    assert mp.extract_non_reasoning_content(inputs) == ["Start End", "Result"]


def test_extract_non_reasoning_content_non_string():
    assert mp.extract_non_reasoning_content(123) == 123


def test_extract_non_reasoning_content_custom_tokens():
    single = "A <r>reason</r> B"
    assert (
        mp.extract_non_reasoning_content(
            single, think_start_token="<r>", think_end_token="</r>"
        )
        == "A  B"
    )

    lst = ["P <r>a</r> Q", "X <r>b</r> Y"]
    assert mp.extract_non_reasoning_content(
        lst, think_start_token="<r>", think_end_token="</r>"
    ) == ["P  Q", "X  Y"]


def test_extract_non_reasoning_content_custom_tag_pairs():
    text = "A<r>x</r>B[THINK]y[/THINK]C"
    assert (
        mp.extract_non_reasoning_content(
            text, think_tag_pairs=[("<r>", "</r>"), ("[THINK]", "[/THINK]")]
        )
        == "ABC"
    )


def test_extract_non_reasoning_content_only_start_token_keeps_default_end():
    """Regression: overriding one side keeps the historical fallback for the other."""
    text = "<reason>draft</think>answer"
    assert (
        mp.extract_non_reasoning_content(text, think_start_token="<reason>")
        == "answer"
    )


def test_extract_non_reasoning_content_only_end_token_keeps_default_start():
    text = "<think>draft</reason>answer"
    assert (
        mp.extract_non_reasoning_content(text, think_end_token="</reason>")
        == "answer"
    )


def test_extract_non_reasoning_content_empty_pairs_raises():
    with pytest.raises(ValueError):
        mp.extract_non_reasoning_content("text", think_tag_pairs=[])


def test_extract_non_reasoning_content_empty_token_raises():
    with pytest.raises(ValueError):
        mp.extract_non_reasoning_content(
            "text", think_start_token="", think_end_token=""
        )


def test_extract_non_reasoning_content_malformed_pairs_raise():
    with pytest.raises(ValueError):
        mp.extract_non_reasoning_content("text", think_tag_pairs=["<r>"])


@pytest.mark.parametrize(
    "text, expected",
    [
        # Output truncated inside the reasoning section: no answer is left.
        # Opt-in only: the default keeps the historical behavior.
        ("<think>unfinished", "<think>unfinished"),
        ("[THINK]unfinished", "[THINK]unfinished"),
    ],
)
def test_extract_non_reasoning_content_unclosed_reasoning_kept_by_default(text, expected):
    assert mp.extract_non_reasoning_content(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("<think>unfinished", ""),
        ("[THINK]unfinished", ""),
        ("  <seed:think>unfinished", ""),
    ],
)
def test_extract_non_reasoning_content_unclosed_reasoning_opt_in(text, expected):
    if "<seed:think>" in text:
        kwargs = {"think_tag_pairs": [("<seed:think>", "</seed:think>")]}
    else:
        kwargs = {}
    assert (
        mp.extract_non_reasoning_content(
            text, strip_unclosed_reasoning=True, **kwargs
        )
        == expected
    )


@pytest.mark.parametrize(
    "text",
    [
        # A tag in the middle of the text is literal content, never truncated.
        "The token <think> appears in the prompt. The answer is 42.",
        "answer is [think] word and 42",
    ],
)
def test_extract_non_reasoning_content_literal_tag_kept(text):
    assert mp.extract_non_reasoning_content(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "Hello <think>unfinished",
        "[THINK]unfinished",
        "<seed:think>unfinished",
    ],
)
def test_extract_non_reasoning_content_keep_unclosed_reasoning(text):
    assert (
        mp.extract_non_reasoning_content(text, strip_unclosed_reasoning=False) == text
    )


def test_extract_non_reasoning_content_case_sensitive():
    text = "A<Think>r</Think>B"
    assert mp.extract_non_reasoning_content(text, case_sensitive=True) == text


def test_extract_non_reasoning_content_orphan_end_tag_keeps_text():
    """A dangling end tag of another format must not drop the preceding answer."""
    text = "A<think>x</think>B[/THINK]C"
    assert mp.extract_non_reasoning_content(text) == "AB[/THINK]C"


@pytest.mark.parametrize(
    "text, expected",
    [
        # Golden cases captured from the pre-change implementation. Every
        # non-Magistral model must keep these outputs byte-identical.
        ("A<think>x</think>B", "AB"),
        ("<think>x", "<think>x"),
        ("  <think>x", "<think>x"),
        ("x</think> answer", "answer"),
        ("a</think>b</think>c", "c"),
        ("A<Think>x</Think>B", "A<Think>x</Think>B"),
        ("<seed:think>x</seed:think>A", "<seed:think>x</seed:think>A"),
        ("token <think> literal", "token <think> literal"),
        ("A<think></think>B", "AB"),
    ],
)
def test_extract_non_reasoning_content_non_magistral_unchanged(text, expected):
    assert mp.extract_non_reasoning_content(text) == expected


def test_extract_non_reasoning_content_raw_repeated_end_tags():
    assert mp.extract_non_reasoning_content_raw("a</think>b</think>c") == "c"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("</think></think>answer 42", "answer 42"),
        ("a</think>b</think>c", "c"),
    ],
)
def test_extract_non_reasoning_content_repeated_end_tags(text, expected):
    """Repeated end tags keep the historical 'after the last tag' semantics."""
    assert mp.extract_non_reasoning_content(text) == expected


def test_extract_non_reasoning_content_raw_keeps_whitespace():
    text = "\n\nStart<think>reasoning</think>\n\nEnd\n\n"
    assert mp.extract_non_reasoning_content_raw(text) == "\n\nStart\n\nEnd\n\n"


def test_extract_non_reasoning_content_raw_only_end_tag():
    text = "  reasoning</think>  answer  "
    assert mp.extract_non_reasoning_content_raw(text) == "  answer  "


@pytest.mark.parametrize(
    "text, expected",
    [
        # The complete section of one format must not hide the unclosed tag of
        # another format: removal and truncation are two separate passes now.
        ("[THINK]done[/THINK]<think>unfinished", ""),
        ("<think>done</think>[THINK]unfinished", ""),
        ("[THINK]done[/THINK]  <think>unfinished", ""),
        ("<think>done</think>\n[THINK]unfinished", ""),
        # An answer before the unclosed tag stays literal, as before.
        ("[THINK]done[/THINK]answer<think>unfinished", "answer<think>unfinished"),
        ("answer[THINK]unfinished", "answer[THINK]unfinished"),
    ],
)
def test_extract_non_reasoning_content_strip_unclosed_is_order_independent(
    text, expected
):
    assert (
        mp.extract_non_reasoning_content(text, strip_unclosed_reasoning=True)
        == expected
    )


@pytest.mark.parametrize(
    "pair",
    [
        (None, "END"),
        ("START", None),
        (123, "END"),
        ("START", 4.5),
        ("", "END"),
        ("START", ""),
    ],
)
def test_extract_non_reasoning_content_non_string_tokens_raise(pair):
    """Tokens are literals: ``None`` must not become the text ``"None"``."""
    with pytest.raises(ValueError):
        mp.extract_non_reasoning_content("text", think_tag_pairs=[pair])


def test_extract_non_reasoning_content_none_token_does_not_eat_text():
    text = "None of these END"
    with pytest.raises(ValueError):
        mp.extract_non_reasoning_content(text, think_tag_pairs=[(None, "END")])


@pytest.mark.parametrize("pairs", [[123], [("<r>", "</r>", "<r>")], ["<r>"]])
def test_extract_non_reasoning_content_malformed_pair_shapes_raise(pairs):
    with pytest.raises(ValueError):
        mp.extract_non_reasoning_content("text", think_tag_pairs=pairs)


def test_extract_non_reasoning_content_warns_on_unknown_tag(monkeypatch):
    """Unknown think-like tags are reported once so the gap is visible."""
    mp._WARNED_TAGS.clear()
    calls = []
    monkeypatch.setattr(
        mp.logger, "warning", lambda *args, **kwargs: calls.append(args)
    )

    text = "<thinking>hmm</thinking> answer"
    assert mp.extract_non_reasoning_content(text) == text
    assert len(calls) == 1
    assert "<thinking>" in calls[0]

    mp.extract_non_reasoning_content(text)
    assert len(calls) == 1
    mp._WARNED_TAGS.clear()
