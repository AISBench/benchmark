from dataclasses import dataclass


@dataclass
class StreamChunk:
    """One emitted chunk, with protocol metadata evaluated only when needed."""

    index: int
    text: str
    output_list: list
    generated_characters: int = 0

    @property
    def is_last(self):
        return self.index == len(self.output_list) - 1

    @property
    def generated_text(self):
        # Joining only at the final emission preserves incremental responses.
        if self.is_last:
            return "".join(self.output_list)
        return ""


def encode_sse(response):
    """Keep the simulator's historical wire representation, not JSON encoding."""
    return f"data: {response}\n\n".replace("'", '"')
