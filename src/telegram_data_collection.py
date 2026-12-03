"""
Telegram Data Collection Script

This script corresponds to the previous:
src/data_collection/export_telegram_with_api.py

Purpose:
- Connect to Telegram API using Telethon
- Export messages from selected chats
- Save raw JSON output
- Save cleaned CSV output
- Add basic structural message features

Important:
Do not hard-code API credentials in the code.
Use environment variables instead:

TELEGRAM_API_ID
TELEGRAM_API_HASH
TELEGRAM_PHONE
"""

import os
import asyncio
from datetime import datetime
from pathlib import Path

import pandas as pd

from utils import (
    ensure_project_directories,
    RAW_SOCIAL_DIR,
    PROCESSED_SOCIAL_DIR,
    clean_text,
    add_basic_text_features,
    save_json,
    save_dataframe,
    safe_filename,
)


# ==============================
# Optional Telethon Import
# ==============================

try:
    from telethon import TelegramClient
except ImportError:
    TelegramClient = None


# ==============================
# Configuration
# ==============================

API_ID = os.getenv("TELEGRAM_API_ID")
API_HASH = os.getenv("TELEGRAM_API_HASH")
PHONE = os.getenv("TELEGRAM_PHONE")

SESSION_NAME = "telegram_message_export_session"

# Limit per chat to avoid collecting too much data accidentally.
MESSAGE_LIMIT_PER_CHAT = 5000


# ==============================
# Helper Functions
# ==============================

def validate_telegram_config():
    """
    Validate Telegram API credentials.
    """
    missing = []

    if not API_ID:
        missing.append("TELEGRAM_API_ID")

    if not API_HASH:
        missing.append("TELEGRAM_API_HASH")

    if not PHONE:
        missing.append("TELEGRAM_PHONE")

    if missing:
        raise EnvironmentError(
            "Missing Telegram environment variables: "
            + ", ".join(missing)
            + "\nPlease define them before running this script."
        )


def telegram_message_to_dict(message, chat_title, chat_id):
    """
    Convert a Telegram message object into a dictionary.
    """
    text = clean_text(message.message)

    return {
        "message_id": message.id,
        "chat_id": chat_id,
        "chat_title": chat_title,
        "date": message.date.isoformat() if message.date else None,
        "sender_id": getattr(message, "sender_id", None),
        "text": text,
        "source": "telegram",
        "direction": "unknown",
        "message_type": "text" if text else "non_text",
        "label": "unlabeled",
    }


async def export_telegram_messages():
    """
    Export Telegram messages from accessible chats.
    """
    if TelegramClient is None:
        raise ImportError(
            "Telethon is not installed. Install it with:\n"
            "python -m pip install telethon"
        )

    validate_telegram_config()
    ensure_project_directories()

    api_id_int = int(API_ID)

    client = TelegramClient(
        SESSION_NAME,
        api_id_int,
        API_HASH
    )

    await client.start(phone=PHONE)

    print("Telegram client started successfully.")

    all_messages = []
    export_metadata = {
        "export_time": datetime.now().isoformat(),
        "message_limit_per_chat": MESSAGE_LIMIT_PER_CHAT,
        "chats": [],
    }

    dialogs = await client.get_dialogs()

    print("Available chats found:", len(dialogs))

    for dialog in dialogs:
        entity = dialog.entity
        chat_title = getattr(entity, "title", None) or getattr(entity, "first_name", None) or "unknown_chat"
        chat_id = getattr(entity, "id", None)

        print("=" * 80)
        print("Exporting chat:", chat_title)

        chat_messages = []

        try:
            async for message in client.iter_messages(entity, limit=MESSAGE_LIMIT_PER_CHAT):
                if not message:
                    continue

                row = telegram_message_to_dict(
                    message=message,
                    chat_title=chat_title,
                    chat_id=chat_id
                )

                if row["text"] != "":
                    chat_messages.append(row)
                    all_messages.append(row)

        except Exception as e:
            print("Error while exporting chat:", chat_title)
            print("Error:", e)
            continue

        export_metadata["chats"].append({
            "chat_title": chat_title,
            "chat_id": chat_id,
            "message_count": len(chat_messages)
        })

        print("Messages exported from this chat:", len(chat_messages))

        # Save chat-level raw JSON
        chat_safe_name = safe_filename(chat_title)
        chat_output_path = RAW_SOCIAL_DIR / f"telegram_{chat_safe_name}_{chat_id}.json"
        save_json(chat_messages, chat_output_path)

    await client.disconnect()

    # Save full raw JSON
    full_raw_path = RAW_SOCIAL_DIR / "telegram_raw_export.json"
    save_json(all_messages, full_raw_path)

    metadata_path = RAW_SOCIAL_DIR / "telegram_export_metadata.json"
    save_json(export_metadata, metadata_path)

    print("=" * 80)
    print("Telegram export completed.")
    print("Total exported text messages:", len(all_messages))
    print("Raw JSON saved to:", full_raw_path)
    print("Metadata saved to:", metadata_path)

    return all_messages


def convert_telegram_messages_to_clean_csv(messages):
    """
    Convert exported Telegram messages to cleaned CSV format.
    """
    ensure_project_directories()

    if not messages:
        print("No messages found.")
        return None

    df = pd.DataFrame(messages)

    # Keep only useful text messages
    df["text"] = df["text"].fillna("").astype(str).apply(clean_text)
    df = df[df["text"] != ""].copy()

    # Add structural features
    df = add_basic_text_features(df, text_column="text")

    # Ensure source column
    df["source"] = "telegram"

    # Initial label is unlabeled. Later pipeline applies weak labeling.
    if "label" not in df.columns:
        df["label"] = "unlabeled"

    # Save cleaned CSV
    output_path = PROCESSED_SOCIAL_DIR / "telegram_clean.csv"
    save_dataframe(df, output_path)

    print("Telegram clean CSV created successfully.")
    print("Shape:", df.shape)
    print("Saved to:", output_path)

    return df


def load_existing_raw_export_and_convert():
    """
    Convert existing raw Telegram JSON export to cleaned CSV.
    Useful if raw export was already created before.
    """
    from utils import load_json

    raw_path = RAW_SOCIAL_DIR / "telegram_raw_export.json"

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw Telegram export not found: {raw_path}"
        )

    messages = load_json(raw_path)
    return convert_telegram_messages_to_clean_csv(messages)


# ==============================
# Main Runner
# ==============================

def main():
    """
    Main function.

    Modes:
    1. Full Telegram API export + clean CSV creation
    2. If API credentials are missing, try converting existing raw JSON
    """
    ensure_project_directories()

    print("=" * 80)
    print("Telegram Data Collection Pipeline Started")
    print("=" * 80)

    if TelegramClient is None:
        print("Telethon is not installed.")
        print("Trying to convert existing raw JSON export instead...")
        load_existing_raw_export_and_convert()
        return

    try:
        messages = asyncio.run(export_telegram_messages())
        convert_telegram_messages_to_clean_csv(messages)

    except EnvironmentError as e:
        print("Telegram API credentials are missing.")
        print(e)
        print("Trying to convert existing raw JSON export instead...")

        try:
            load_existing_raw_export_and_convert()
        except Exception as conversion_error:
            print("Could not convert existing raw export.")
            print("Reason:", conversion_error)

    print("=" * 80)
    print("Telegram Data Collection Pipeline Finished")
    print("=" * 80)


if __name__ == "__main__":
    main()