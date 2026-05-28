from __future__ import annotations

import asyncio
import logging

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from helpdesk_rag.config import load_settings
from helpdesk_rag.history import SQLiteChatHistory
from helpdesk_rag.rag import RagPipeline


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
LOGGER = logging.getLogger(__name__)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context
    if update.message:
        LOGGER.info("Received /start from chat_id=%s", update.effective_chat.id if update.effective_chat else "unknown")
        await update.message.reply_text(
            "Привіт. Я IT Service Desk RAG-асистент. Постав питання про доступ, VPN, безпеку або обладнання."
        )
        LOGGER.info("Replied to /start")


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context
    if update.message:
        await update.message.reply_text(
            "/start - почати\n"
            "/clear - очистити історію цього чату\n"
            "/help - показати команди\n\n"
            "Будь-яке інше повідомлення буде оброблене через RAG."
        )


async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    history: SQLiteChatHistory = context.application.bot_data["history"]
    if update.effective_chat:
        history.clear(update.effective_chat.id)
    if update.message:
        await update.message.reply_text("Історію цього чату очищено.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return

    question = update.message.text or ""
    if not question.strip():
        return

    rag: RagPipeline = context.application.bot_data["rag"]
    history: SQLiteChatHistory = context.application.bot_data["history"]
    chat_id = update.effective_chat.id

    LOGGER.info("Received user message chat_id=%s length=%s", chat_id, len(question))
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    recent_history = history.recent(chat_id)
    try:
        result = await asyncio.to_thread(rag.answer, question, history=recent_history)
    except Exception:
        LOGGER.exception("Failed to answer Telegram message")
        await update.message.reply_text("Не вдалося обробити питання. Перевірте індекс, ключі та логи.")
        return

    history.add(chat_id, "user", question)
    history.add(chat_id, "assistant", result.answer)
    await update.message.reply_text(result.answer)
    LOGGER.info("Replied to chat_id=%s sources=%s", chat_id, result.sources)


def build_application() -> Application:
    settings = load_settings()
    application = Application.builder().token(settings.require_telegram_token()).build()
    application.bot_data["rag"] = RagPipeline(settings)
    application.bot_data["history"] = SQLiteChatHistory(settings.chat_history_db)
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("clear", clear))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    return application


def main() -> None:
    application = build_application()
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
