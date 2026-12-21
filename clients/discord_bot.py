"""Bot Discord relié à l'API FastAPI : /start, /ask, /analyze, /history, /tickets,
/create_ticket, /approve et /cancel, plus les photos envoyées en message privé.

La logique est dans maintidoc.bot.discord_bot. Lancement : uv run maintidoc-discord, ou
uv run python clients/discord_bot.py, avec DISCORD_BOT_TOKEN dans .env.
"""

from maintidoc.bot.discord_bot import main

if __name__ == "__main__":
    main()
