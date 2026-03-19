from aiogram import Router, F
from aiogram.filters import CommandStart
from aiogram.types import Message
from core.orchestrator import handle_message
import tg_bot.keyboards as kb

router = Router()


@router.message(CommandStart())
async def cmd_start(message: Message):
    await message.answer(
        "Привет! Я ассистент-рыболов 🎣 — задавайте вопросы о снастях, технике, местах "
        "или напишите «Запиши меня на рыбалку 12.08 в 7:00».",
        reply_markup=kb.main,
    )


@router.message(F.text)
async def answer(message: Message):
    text = message.text.strip()
    chat_id = str(message.chat.id)
    reply = handle_message(chat_id, text, biz_id="fishing")
    await message.answer(reply, reply_markup=kb.main)
