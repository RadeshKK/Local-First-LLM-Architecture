from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .ollama_client import OllamaClient


@dataclass
class NotesEngineConfig:
    llm_model: str = "mistral"
    embed_model: str = "nomic-embed-text"
    max_chunks: int = 8  # Reduced to avoid context window limits
    temperature: float = 0.2
    num_predict: int = 2048  # Cap output length so generation finishes in time


class NotesEngine:
    """
    Dedicated "engine" for:
    - summarising your textbooks
    - generating structured notes on a requested topic

    It uses retrieval over your PDF textbooks + Mistral-7B for generation.
    """

    def __init__(
        self,
        index: object,
        client: OllamaClient | None = None,
        config: NotesEngineConfig | None = None,
    ) -> None:
        self.index = index
        self.client = client or OllamaClient()
        self.config = config or NotesEngineConfig()

    def _build_context(self, chunks: List[object], *, max_chars: int = 12000) -> str:
        """
        Build context from chunks, truncating if needed to fit within token limits.
        Rough estimate: 1 token ≈ 4 chars, so 12000 chars ≈ 3000 tokens.
        Reserve ~1000 tokens for system prompt + user prompt template.
        """
        lines: list[str] = []
        total_len = 0
        for i, ch in enumerate(chunks, start=1):
            document_title = getattr(ch, "document_title", "Unknown")
            text = getattr(ch, "text", "").strip()
            chunk_header = f"[Chunk {i} | Source: {document_title}]\n"
            chunk_text = text
            chunk_full = chunk_header + chunk_text + "\n\n"
            
            if total_len + len(chunk_full) > max_chars:
                # Truncate this chunk to fit
                remaining = max_chars - total_len - len(chunk_header) - 10
                if remaining > 100:  # Only include if we have meaningful space
                    chunk_text = chunk_text[:remaining] + "... [truncated]"
                    lines.append(chunk_header + chunk_text + "\n")
                break
            
            lines.append(chunk_full)
            total_len += len(chunk_full)
        
        return "\n".join(lines)

    def notes_for_topic(self, topic: str) -> str:
        """
        Main entrypoint: given a topic (e.g. "Fourier Transform basics"),
        return structured, exam-ready notes based on your PDF textbooks.
        """
        cfg = self.config
        chunks = self.index.top_k_for_query(
            query=topic,
            k=cfg.max_chunks,
            embedder=self.client,
            embed_model=cfg.embed_model,
        )
        if not chunks:
            return "I could not find any relevant content in the indexed PDFs for that topic."

        return self.notes_from_chunks(topic=topic, chunks=chunks)

    def notes_from_chunks(self, *, topic: str, chunks: List[object]) -> str:
        cfg = self.config
        context = self._build_context(chunks)
        system = (
            "You are an expert tutor helping a student prepare notes for exams.\n"
            "You are given context chunks from their textbooks. Use ONLY this context.\n"
            "Write concise, well-structured notes with:\n"
            "- section headings\n"
            "- bullet points\n"
            "- short explanations and key formulas\n"
            "- where helpful, tiny examples.\n"
            "If the topic is only partially covered, state the limits clearly."
        )
        prompt = (
            f"Student topic: {topic}\n\n"
            f"Textbook context:\n{context}\n\n"
            "Now write high-quality study notes for the student on this topic."
        )
        # Use streaming so we don't hit a single long timeout; collect and return
        out: List[str] = []
        for chunk in self.client.generate_stream(
            model=cfg.llm_model,
            prompt=prompt,
            system=system,
            temperature=cfg.temperature,
            num_predict=cfg.num_predict,
        ):
            out.append(chunk)
        return "".join(out)

