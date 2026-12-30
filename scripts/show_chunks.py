"""Shows how the documents are read and split. Usage: python -m scripts.show_chunks"""

from app.config import Settings
from app.connectors.local import LocalConnector
from app.embedding.sentence_transformer import SentenceTransformerEmbedder
from app.processing.chunk import Chunker
from app.processing.extract import extract
from app.processing.metadata import find_policy_info
from app.processing.models import SkipFile


def main() -> None:
    settings = Settings()
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    chunker = Chunker(embedder.count_tokens, embedder.max_tokens, settings.chunk_words, settings.chunk_overlap_words)
    connector = LocalConnector(settings.local_folder)
    for file in connector.list_files():
        try:
            blocks = extract(connector.download(file), file.kind)
        except SkipFile as reason:
            print(f"SKIP  {file.path}: {reason}")
            continue
        chunks = chunker.split(blocks)
        longest = max(embedder.count_tokens(chunk.search_text) for chunk in chunks)
        info = find_policy_info(blocks)
        print(f"OK    {file.path}: {len(chunks)} chunks, longest {longest} tokens, "
              f"code={info.code} version={info.version} effective={info.effective_date}")
        print(f"      [{chunks[-1].heading}] p{chunks[-1].page}: {chunks[-1].text[:150]!r}")


if __name__ == "__main__":
    main()
