"""Bot Telegram relié à l'API FastAPI : /start, /ask, /analyze, /history, /tickets,
/create_ticket, /approve et /cancel (livrable L4.1).

La logique est dans maintidoc.bot.telegram. Lancement : uv run maintidoc-bot, ou
uv run python clients/telegram_bot.py, avec TELEGRAM_BOT_TOKEN dans .env.
"""

from maintidoc.bot.telegram import main

if __name__ == "__main__":
    main()
