from openai import OpenAI

from src.speech_bot.core.config import MODEL_NAME, WHISPER_SERVER_URL
from src.speech_bot.core.logger import logger


def _model_id(model: str) -> str:
    if "/" in model:
        return model
    return f"Systran/faster-whisper-{model}"


def transcribe_audio(audio_path: str) -> str | None:
    if not audio_path:
        logger.warning("В функцию transcribe_audio был передан пустой путь к файлу.")
        return None

    try:
        logger.info(f"Начинаю транскрибацию файла: {audio_path}")
        client = OpenAI(base_url=f"{WHISPER_SERVER_URL}/v1", api_key="not-needed")

        with open(audio_path, "rb") as f:
            result = client.audio.transcriptions.create(
                model=_model_id(MODEL_NAME),
                file=f,
                language="ru",
            )

        text = result.text.strip()

        if text:
            logger.success(f"Файл успешно транскрибирован. Длина текста: {len(text)}.")
        else:
            logger.warning(f"Транскрибация файла {audio_path} дала пустой результат (возможно, в аудио тишина).")

        return text

    except Exception:
        logger.exception(f"Произошла ошибка во время транскрибации файла: {audio_path}")
        return None
