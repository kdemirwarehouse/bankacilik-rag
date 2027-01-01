"""The list of source documents and where their files live on disk."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9-]+$")
    title: str
    institution: str
    published: str | None = None
    format: Literal["pdf", "html"]
    url: HttpUrl
    content_selector: str | None = None

    @property
    def citation_metadata(self) -> dict[str, str | None]:
        """Stored with every chunk and shown next to an answer."""
        return {
            "title": self.title,
            "institution": self.institution,
            "published": self.published,
            "url": str(self.url),
        }

    def file_path(self, raw_dir: Path) -> Path:
        return raw_dir / f"{self.id}.{self.format}"


def load_sources(sources_file: Path) -> list[Source]:
    content = yaml.safe_load(sources_file.read_text(encoding="utf-8"))
    sources = [Source.model_validate(entry) for entry in content["sources"]]
    ids = [source.id for source in sources]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate source id in {sources_file}")
    return sources
