# RAG Telegram Assistant

Homework project for the 2-day RAG workshop: indexing -> retrieval -> prompt -> answer in a Telegram chat.

The demo domain is an internal IT support knowledge base. The corpus is synthetic and lives in `data/`.

## What is implemented

- Loads Markdown, CSV, and optional PDF documents from `data/`.
- Splits documents into chunks.
- Creates OpenAI embeddings.
- Stores vectors in ChromaDB with stable IDs and metadata, including `source`.
- Routes questions by topic before retrieval.
- Retrieves relevant chunks with `collection.query(..., query_embeddings=..., k=...)`.
- Generates answers with a strict "answer only from context" prompt.
- Adds source citations in `[source=...]` format.
- Runs as a Telegram bot.
- Stores Telegram chat history in SQLite.
- Includes a small retrieval/routing evaluation command.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
cp .env.example .env
```

Fill `.env`:

```bash
OPENAI_API_KEY=<your-openai-api-key>
TELEGRAM_BOT_TOKEN=<your-telegram-bot-token>
```

Do not commit `.env`.

## Index documents

```bash
.venv/bin/helpdesk-rag index --reset
```

## Ask from CLI

```bash
.venv/bin/helpdesk-rag ask "Як скинути пароль?"
.venv/bin/helpdesk-rag ask "Що робити, якщо VPN не підключається?"
```

## Run Telegram bot

```bash
.venv/bin/helpdesk-rag-bot
```

In Telegram:

- `/start` - short intro.
- `/help` - commands.
- `/clear` - clear this chat history.
- Any normal message - ask the RAG assistant.

## Evaluate routing and sources

```bash
.venv/bin/helpdesk-rag evaluate
```

The evaluation file is `eval/questions.csv`. It checks whether routing selected the expected route and whether retrieval returned the expected source.

## Add your own documents

Put files into `data/`:

- `*.md` for policies, instructions, and checklists.
- `*.csv` where each row is indexed as a separate document.
- `*.pdf` for text PDFs.

Then rebuild the index:

```bash
.venv/bin/helpdesk-rag index --reset
```
