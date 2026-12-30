# Google Drive RAG

Ask questions about the documents in a Google Drive folder. The service copies the text of the
documents into a local search index, finds the passages that match a question, and lets Gemini answer
**only** from those passages, with sources. If the documents don't contain the answer, it says so.

## How it works

```mermaid
flowchart TB
    subgraph Sync["POST /sync-drive (admin key)"]
        Drive["Google Drive or local folder"] --> Diff["Find new, changed, renamed and deleted files"]
        Diff --> Extract["Extract text, tables, OCR"]
        Extract --> Chunk["Split by heading"]
        Chunk --> Embed["Embed with MiniLM"]
    end
    Embed --> SQLite[("SQLite: text, metadata,<br/>embeddings, BM25 index")]
    Embed --> FAISS[("FAISS: vectors")]
    subgraph Ask["POST /ask"]
        Key["API key gives the role"] --> Access["Keep only readable documents,<br/>current versions, no duplicates"]
        Access --> Search["Vector search + BM25, combined"]
        Search --> Gemini["Gemini answers with exact quotes"]
        Gemini --> Verify["Check every quote"]
        Verify --> Answer["Answer and sources"]
    end
    SQLite --> Access
    SQLite --> Search
    FAISS --> Search
```

| Folder | Job |
|---|---|
| `app/connectors` | Read files from Google Drive or a local folder (same interface) |
| `app/processing` | Extract text, tables and policy details; split into chunks |
| `app/embedding` | Turn text into vectors |
| `app/storage` | SQLite, FAISS, and keeping them in step |
| `app/search` | Retrieval, version choice, prompt, answer checks, cache |
| `app/llm` | The language model interface and Gemini |
| `app/api` | Web endpoints and wiring |
| `app/sync.py`, `app/security.py`, `app/config.py` | Sync logic, roles and access, settings |

## Quick start with local files (Mac)

You need [Homebrew](https://brew.sh). Run these inside the project folder.

1. Install the tools:

   ```bash
   brew install uv tesseract
   ```

2. Create a Python 3.11 environment:

   ```bash
   uv venv --python 3.11 .venv
   ```

3. Install the packages:

   ```bash
   uv pip install --python .venv/bin/python -r requirements.txt
   ```

4. Create your `.env` settings file, with random API keys for the three roles:

   ```bash
   .venv/bin/python -m scripts.create_env
   ```

5. Create a key in [Google AI Studio](https://aistudio.google.com/apikey), then open `.env` and paste it after
   `GEMINI_API_KEY=`. The default model has a free tier.

6. Start the server. The first start downloads the embedding model (about 90 MB).

   ```bash
   .venv/bin/uvicorn app.api.main:create_app --factory --port 8000
   ```

7. Open <http://127.0.0.1:8000/docs>, click **Authorize** and paste the **admin** key from `.env`
   (the part before `:admin`). Run **POST /sync-drive**, then ask something with **POST /ask**.

## Google Drive setup

A service account is a robot Google user. It sees only the folders that you share with it.

1. Open the [Google Cloud Console](https://console.cloud.google.com) and create a project.
2. Go to **APIs & Services → Library**, search for **Google Drive API** and click **Enable**.
3. Go to **IAM & Admin → Service Accounts → Create service account**. Give it a name. It needs no roles.
4. Open the new account, then **Keys → Add key → Create new key → JSON**. A file is downloaded.
   (If your organisation blocks key creation, use a personal Google account for this test.)
5. Move that file into the project folder and name it `service-account.json`. Git ignores it. Never share it.
6. In Google Drive, create a folder and upload the contents of `sample_data/drive_upload`, keeping the subfolders.
   To test Google Docs too, open `Compliance_Policy.docx` and `Leave_Policy.docx`, choose
   **File → Save as Google Docs**, and remove the two originals.
7. Share the folder with the service account's email address (it ends in `.iam.gserviceaccount.com`) as **Viewer**.
8. Copy the folder ID: the last part of the folder's web address, after `/folders/`.
9. Edit `.env`, then restart the server and sync:

   ```
   CONNECTOR=gdrive
   GDRIVE_FOLDER_ID=your-folder-id
   ```

Switching between `local` and `gdrive` replaces the indexed documents at the next sync.

## API

Every endpoint except `/health` needs an `X-API-Key` header.

| Endpoint | Who | Purpose |
|---|---|---|
| `POST /ask` | any key | Ask a question |
| `POST /sync-drive` | admin | Sync and wait for the result |
| `POST /sync-drive?background=true` | admin | Start a sync and return at once (202) |
| `GET /sync-drive/status` | admin | State and result of the last sync |
| `GET /health` | open | Is the service ready? |

```bash
curl -X POST http://127.0.0.1:8000/ask -H "X-API-Key: YOUR_EMPLOYEE_KEY" -H "Content-Type: application/json" -d '{"query": "What is our refund policy?"}'
```

The reply has this shape:

```json
{"answer": "...", "sources": ["Refund_Policy.pdf"]}
```

Optional filters: `{"query": "...", "filters": {"folder": "Policies", "file_name": "...", "policy_code": "...", "version": "..."}}`

A sync returns counts and file lists. This is the first sync of the sample data (lists shortened):

```json
{"added": 12, "updated": 0, "renamed": 0, "deleted": 0, "unchanged": 0, "skipped": 4, "failed": 0,
 "skipped_files": [{"file": "Edge_Cases/Corrupt_Report.pdf", "reason": "corrupt PDF"}]}
```

| Code | Meaning |
|---|---|
| 401 / 403 | Wrong key / this key may not sync |
| 409 | A sync is already running |
| 422 | Invalid request, including any unknown field such as `role` |
| 502 | The source could not be listed. Nothing was changed |
| 503 | Gemini is not set up or not reachable |

## Tests and sample outputs

```bash
.venv/bin/python -m pytest
```

These tests need no key or internet once the embedding model is downloaded. They use the real embedding model,
FAISS, OCR and Google client library. Google's servers and Gemini are simulated, so they prove that the right
facts reach Gemini, not how Gemini words the answer. To ask the real Gemini (uses your quota):

```bash
.venv/bin/python -m pytest -m live
```

With the server running and synced, save all real answers to `sample_outputs.md`:

```bash
.venv/bin/python -m scripts.ask_questions
```

Then follow `sample_data/sync_changes/INSTRUCTIONS.txt`, sync again, and add the new answers:

```bash
.venv/bin/python -m scripts.ask_questions --append --title "After the changes"
```

To see how each file is read and split: `.venv/bin/python -m scripts.show_chunks`

## Docker

```bash
docker build -t rag-drive .
```

With local files:

```bash
docker run --rm -p 8000:8000 --env-file .env -e CONNECTOR=local -v rag-data-local:/app/data -v "$PWD/sample_data:/app/sample_data:ro" rag-drive
```

With Google Drive:

```bash
docker run --rm -p 8000:8000 --env-file .env -e CONNECTOR=gdrive -v rag-data:/app/data -v "$PWD/service-account.json:/app/service-account.json:ro" rag-drive
```

## Changing the settings

- **Secrets and settings:** `.env`. All names and defaults are in `app/config.py`.
- **Roles and restricted files:** `config/access.yaml`. Restart to apply; no sync needed.
- **Another vector store (such as OpenSearch):** write a class with the methods of `VectorStore` in
  `app/storage/vector_store.py`, and create it in `build_services` in `app/api/main.py`.
- **Another LLM:** write a class with the `generate_json` method from `app/llm/base.py`, and create it in the same place.
- **After changing extraction or chunking code:** increase `PIPELINE_VERSION` in `app/sync.py`, so that every file is processed again.

## Design decisions

**SQLite is the main record; FAISS is a copy.** Two stores can't share one transaction, so a crash could leave
them different. SQLite is written first and keeps every embedding. At startup the IDs are compared, and FAISS is
rebuilt if they differ. IDs are never reused, so equal IDs mean equal content.

**Hybrid search.** Vectors find meaning ("lose my laptop" finds "stolen laptop"). BM25 finds exact words and
codes. Reciprocal rank fusion combines the two rankings without comparing their different scores.

**Access is checked before the search.** The list of readable chunks is built first, and both searches look only
inside it. Restricted text can't reach the prompt, so no prompt trick can reveal it. A blocked question gets the same
reply as an unknown one, so it doesn't reveal that the file exists.

**Versions are chosen by code, not by the LLM.** For each policy code, only the highest version already in effect
is searched. Words such as "previous" or "version 1.0" in the question bring the others back, labelled as not current.

**Answers must be backed by quotes.** Gemini returns JSON with an exact quote for each source. The service checks
that each quote is in the document. Sources without a real quote are dropped, and an answer with none becomes "not found".

**Prompt injection has several defences.** Document text is escaped and labelled as untrusted, obvious
instruction-like lines are removed, and Gemini has no tools it could be tricked into using.

**Drive listing is all or nothing.** Drive returns an *empty list*, not an error, for a folder it can't see. The sync
checks the root folder first; otherwise un-sharing it would look like "every file was deleted".

**Renames cost nothing.** File names live in one table and are not part of the embedded text, so a rename needs no
new embeddings.

**Chunk size.** The target is 200 words, but MiniLM reads at most 256 tokens and ignores the rest. The token limit
wins, so nothing is silently cut off.

**Nothing is stored at Gemini on purpose.** The Gemini API keeps each request by default. This service turns that off
(`store=False` in `app/llm/gemini.py`).

## Limitations

- The quote check proves that a quote exists, not that the answer interprets it correctly.
- Questions and the matching passages are sent to Google. On Gemini's free tier, Google may use them to improve its
  products; on the paid tier it does not. Use the paid tier for real company documents. Embedding and OCR run locally.
- The free tier has usage limits and can be overloaded. `/ask` then returns 503 with the reason. The default model,
  `gemini-3.5-flash-lite`, was chosen because `gemini-3.8-flash` often timed out on the free tier during testing.
- Files are restricted by path. Moving a restricted file out of a restricted folder can open it to everyone,
  so also restrict by file name, as `config/access.yaml` does.
- A question about an old version is recognised by English keywords, which can miss unusual wording.
- If a file fails to download, its previous text stays searchable until a later sync succeeds.
- OCR reads English only, and only pages with no text at all. Images inside normal pages are ignored.
- Drive exports of Google Docs are limited to 10 MB by Google. Sheets, Slides and shortcuts are skipped.
- Dates such as 01/04/2026 are read day first.
- Run one server process: the FAISS index is in its memory. For more, use a shared vector store.
- The local connector recognises files by inode. Programs that save by replacing the file make an edit look like
  one deletion and one addition. The result is still correct.
- Syncs start only when requested. There is no schedule.
