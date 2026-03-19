import logging
from aiogram import Bot, Dispatcher, F
from tg_bot.handlers import router

import asyncio

import config


bot = Bot(token=config.TELEGRAM_TOKEN)
dp = Dispatcher()


async def main():
    dp.include_router(router)
    await dp.start_polling(bot)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("exit")
