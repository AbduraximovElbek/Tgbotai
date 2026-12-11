import asyncio
import logging
import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# Lokal kompyuterda .env faylidan kalitlarni yuklash
load_dotenv()

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

if not TELEGRAM_TOKEN:
    raise RuntimeError(
        "TELEGRAM_BOT_TOKEN topilmadi! Render Environment bo'limiga TELEGRAM_BOT_TOKEN ni qo'shing."
    )

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY topilmadi! Render Environment bo'limiga GEMINI_API_KEY ni qo'shing."
    )

# Asosiy va zaxira (fallback) modellar ro'yxati
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
]

SYSTEM_PROMPT = (
    "You are a helpful, concise AI assistant inside Telegram. "
    "Answer clearly and format responses so they are easy to read on mobile."
)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

ai_client = genai.Client(api_key=GEMINI_API_KEY)
chat_histories: dict[int, list[types.Content]] = {}


async def generate_with_fallback(history: list[types.Content]) -> str:
    """Model band bo'lganda (503/429) qayta urinadi va zaxira modellarga o'tadi."""
    last_error = None

    for model_id in FALLBACK_MODELS:
        for attempt in range(2):
            try:
                response = await ai_client.aio.models.generate_content(
                    model=model_id,
                    contents=history,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.7,
                    ),
                )
                if response.text:
                    return response.text
            except errors.APIError as exc:
                last_error = exc
                if exc.code in (429, 500, 503, 504):
                    logger.warning(
                        "%s modeli band (kod %s, urinish %d). Qayta urinilmoqda...",
                        model_id,
                        exc.code,
                        attempt + 1,
                    )
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                raise

    if last_error:
        raise last_error
    raise RuntimeError("Barcha modellardan bo'sh javob qaytdi.")


async def send_chunked_reply(update: Update, text: str, max_length: int = 4096) -> None:
    """Telegramning 4096 belgilik limitidan oshgan javoblarni bo'lib yuboradi."""
    if not text:
        await update.message.reply_text("Bo'sh javob qaytdi. Iltimos, qayta urinib ko'ring.")
        return
    for i in range(0, len(text), max_length):
        await update.message.reply_text(text[i : i + max_length])


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Foydalanuvchini kutib oladi va oldingi suhbat tarixini tozalaydi."""
    chat_histories.pop(update.effective_chat.id, None)
    await update.message.reply_text(
        "Salom! Menga istalgan savol yoki xabar yuboring, men AI yordamida javob beraman.\n"
        "Suhbat tarixini tozalash uchun istalgan vaqtda /reset buyrug'ini yuboring."
    )


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Joriy chat uchun suhbat xotirasini tozalaydi."""
    chat_histories.pop(update.effective_chat.id, None)
    await update.message.reply_text("Suhbat xotirasi tozalandi.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Kelgan matnli xabarlarni Geminiga yuboradi va javob qaytaradi."""
    if not update.message or not update.message.text:
        return

    chat_id = update.effective_chat.id
    user_text = update.message.text

    await update.effective_chat.send_action(ChatAction.TYPING)

    history = chat_histories.setdefault(chat_id, [])
    user_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=user_text)],
    )
    request_contents = history + [user_message]

    try:
        reply_text = await generate_with_fallback(request_contents)
        history.append(user_message)
        history.append(
            types.Content(
                role="model",
                parts=[types.Part.from_text(text=reply_text)],
            )
        )
        if len(history) > 20:
            chat_histories[chat_id] = history[-20:]

        await send_chunked_reply(update, reply_text)
    except Exception as exc:
        logger.exception("AI javob yaratishda xatolik yuz berdi: %s", exc)
        await update.message.reply_text(
            "Hozir Google AI serverlari juda band. Bir necha soniyadan so'ng qayta yozib ko'ring."
        )


def main() -> None:
    """Render.com da Webhook, kompyuterda esa Polling rejimida ishga tushiradi."""
    app = Application.builder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("reset", reset_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    webhook_url = os.environ.get("RENDER_EXTERNAL_URL", "").strip()
    if webhook_url:
        port = int(os.environ.get("PORT", 10000))
        clean_url = webhook_url.rstrip("/")
        logger.info("Bot Render Webhook rejimida ishga tushdi (%s, port %d)", clean_url, port)
        app.run_webhook(
            listen="0.0.0.0",
            port=port,
            url_path=TELEGRAM_TOKEN,
            webhook_url=f"{clean_url}/{TELEGRAM_TOKEN}",
            allowed_updates=Update.ALL_TYPES,
        )
    else:
        logger.info("Bot lokal Polling rejimida ishga tushdi... To'xtatish uchun Ctrl+C bosing.")
        app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
