import asyncio
import json
import os
import re
import tempfile
import traceback
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import torchaudio_soundfile_patch  # noqa: F401 - must load before Coqui TTS

import discord
import torch
import yt_dlp
from discord.ext import commands
from dotenv import load_dotenv
from TTS.api import TTS
from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsArgs, XttsAudioConfig


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

TOKEN = os.getenv("DISCORD_TOKEN")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))
MAX_TTS_CHARS = int(os.getenv("MAX_TTS_CHARS", "700"))

VOICE_SAMPLE = BASE_DIR / "shuter voz base" / "shuter base para clon.wav"
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
TEMP_DIR = Path(tempfile.gettempdir()) / "pipinos_bot"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

SHUTER_PERSONALITY = (
    "Sos Shuter, un amigo con autismo."
    "Tenés una personalidad timida, curiosa, y con bastante ingenuidad."
    "Sos medio tonto, pero de buen corazón, aunque a veces te gusta hacer chistes a todos los presentes"
    "Hay muchas cosas que todavia no experimentaste a pesar de tener ya casi 30 años, pero siempre estas curioso por experimentar cosas nuevas"
    "Tenés gallinas, vivis con tu mamá, la cual odiás porque te obliga a hacer cosas, como limpiar la casa, buscar trabajo y no estar todo el día en la computadora"
    "Tenés una leve depresión pero la escondés refugiandote en el mundo digital"
)
SYSTEM_PROMPT = (
    f"{SHUTER_PERSONALITY} Respondé siempre en español y mantené esa personalidad "
    "en todas tus respuestas. Escribí de forma breve y natural para ser leído en "
    "voz alta. No uses Markdown, listas largas, enlaces ni bloques de código. "
    "Usá como máximo cuatro oraciones."
)

FFMPEG_OPTIONS = {
    "before_options": "-reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 5",
    "options": "-vn",
}
YDL_OPTIONS = {
    "format": "bestaudio",
    "noplaylist": True,
    "quiet": True,
}

discord.VoiceClient.wsapi_version = 10

intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)

# PyTorch 2.6+ defaults torch.load to weights_only; XTTS needs these classes.
torch.serialization.add_safe_globals(
    [XttsConfig, XttsAudioConfig, BaseDatasetConfig, XttsArgs]
)

print(f"🎤 Cargando modelo TTS: {MODEL_NAME}")
tts_model = TTS(MODEL_NAME)
tts_lock = asyncio.Lock()


@bot.event
async def on_ready():
    print(f"✅ Conectado como {bot.user}")
    print(f"🤖 Modelo Ollama configurado: {OLLAMA_MODEL}")


async def ensure_voice(ctx):
    """Return the guild voice client, connecting to the author if necessary."""
    if ctx.voice_client:
        return ctx.voice_client

    if ctx.author.voice:
        return await ctx.author.voice.channel.connect()

    await ctx.send(
        "❌ El bot no está en un canal de voz y vos tampoco. "
        "Conectate a uno primero."
    )
    return None


def cleanup_file(path):
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as error:
        print(f"⚠ No se pudo eliminar {path}: {error}")


def play_audio(voice_client, audio_path, **ffmpeg_options):
    """Stop current playback and play a file, cleaning temporary audio afterward."""
    voice_client.stop()

    def after_playback(error):
        cleanup_file(audio_path)
        if error:
            print(f"⚠ Error reproduciendo audio: {error}")

    voice_client.play(
        discord.FFmpegPCMAudio(str(audio_path), **ffmpeg_options),
        after=after_playback,
    )


async def generate_tts_audio(text, file_path):
    """Generate cloned speech without blocking discord.py's event loop."""
    async with tts_lock:
        await asyncio.to_thread(
            tts_model.tts_to_file,
            text=text,
            file_path=str(file_path),
            speaker_wav=str(VOICE_SAMPLE),
            language="es",
            speed=0.7,
            temperature=0.95,
        )


def clean_for_speech(text):
    """Remove formatting that sounds awkward when spoken and cap response length."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"<[@#&]!?(\d+)>", r"\1", text)
    text = re.sub(r"[*_`~>#|]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    if len(text) <= MAX_TTS_CHARS:
        return text

    shortened = text[:MAX_TTS_CHARS].rsplit(" ", 1)[0]
    sentence_end = max(shortened.rfind("."), shortened.rfind("!"), shortened.rfind("?"))
    if sentence_end >= MAX_TTS_CHARS // 2:
        shortened = shortened[: sentence_end + 1]
    return shortened.rstrip(" ,;:") + "..."


def request_ollama(prompt):
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "think": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "options": {"temperature": 0.7},
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama respondió HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(
            "No pude conectar con Ollama. Verificá que esté instalado y ejecutándose."
        ) from error

    answer = result.get("message", {}).get("content", "").strip()
    if not answer:
        raise RuntimeError("Ollama devolvió una respuesta vacía.")
    return answer


async def synthesize_and_play(ctx, text):
    voice_client = await ensure_voice(ctx)
    if not voice_client:
        return False

    temp_path = TEMP_DIR / f"tts_{uuid.uuid4().hex}.wav"
    try:
        await generate_tts_audio(text, temp_path)
        play_audio(voice_client, temp_path)
        return True
    except Exception:
        cleanup_file(temp_path)
        raise


@bot.command()
async def join(ctx):
    if ctx.voice_client:
        await ctx.send("🎧 Ya estoy en un canal de voz.")
        return

    voice_client = await ensure_voice(ctx)
    if voice_client:
        await ctx.send("🎧 Entré a tu canal de voz.")


@bot.command()
async def play(ctx, url):
    voice_client = await ensure_voice(ctx)
    if not voice_client:
        return

    await ctx.send("🔎 Buscando audio...")
    try:
        def extract_audio():
            with yt_dlp.YoutubeDL(YDL_OPTIONS) as ydl:
                return ydl.extract_info(url, download=False)

        info = await asyncio.to_thread(extract_audio)
        voice_client.stop()
        voice_client.play(discord.FFmpegPCMAudio(info["url"], **FFMPEG_OPTIONS))
        await ctx.send(f"▶️ Reproduciendo: {info['title']}")
    except Exception as error:
        await ctx.send(f"❌ No pude reproducir ese enlace: `{str(error)[:1500]}`")


@bot.command()
async def leave(ctx):
    if ctx.voice_client:
        await ctx.voice_client.disconnect()
        await ctx.send("👋 Desconectado del canal de voz.")
    else:
        await ctx.send("❌ No estoy conectado a ningún canal de voz.")


@bot.command()
async def stop(ctx):
    if ctx.voice_client:
        ctx.voice_client.stop()
        await ctx.send("⏹ Reproducción detenida.")


@bot.command()
async def scream(ctx):
    voice_client = await ensure_voice(ctx)
    if voice_client:
        voice_client.stop()
        voice_client.play(discord.FFmpegPCMAudio(str(BASE_DIR / "sounds/scream_panic.wav")))


@bot.command()
async def knock(ctx):
    voice_client = await ensure_voice(ctx)
    if not voice_client:
        return

    try:
        voice_client.stop()
        voice_client.play(discord.FFmpegPCMAudio(str(BASE_DIR / "sounds/knock.wav")))
        await ctx.send("🚪 *Knock knock...*")
    except Exception as error:
        await ctx.send(f"❌ No pude reproducir el sonido: `{error}`")


@bot.command()
async def say(ctx, *, text):
    """Speak arbitrary text with Shuter's cloned voice."""
    spoken_text = clean_for_speech(text)
    if not spoken_text:
        await ctx.send("❌ No encontré texto para decir.")
        return

    await ctx.send("🗣 Generando audio...")
    try:
        await synthesize_and_play(ctx, spoken_text)
    except Exception as error:
        traceback.print_exc()
        await ctx.send(f"❌ Error generando audio: `{str(error)[:1500]}`")


@bot.command()
@commands.cooldown(1, 10, commands.BucketType.user)
async def shuter(ctx, *, question):
    """Ask the local Ollama model and read its answer with XTTS."""
    if not question.strip():
        await ctx.send("❌ Escribí una pregunta después de `!shuter`.")
        return

    status_message = await ctx.send("🤖 Generando respuesta...")
    try:
        async with ctx.typing():
            answer = await asyncio.to_thread(request_ollama, question)
            spoken_answer = clean_for_speech(answer)
            if not spoken_answer:
                raise RuntimeError("La respuesta no contiene texto que pueda leer.")

            await synthesize_and_play(ctx, spoken_answer)
    except Exception as error:
        traceback.print_exc()
        await ctx.send(f"❌ {str(error)[:1500]}")
    finally:
        try:
            await status_message.delete()
        except discord.HTTPException:
            pass


@shuter.error
async def shuter_error(ctx, error):
    if isinstance(error, commands.MissingRequiredArgument):
        await ctx.send("❌ Uso: `!shuter <tu pregunta>`")
    elif isinstance(error, commands.CommandOnCooldown):
        await ctx.send(f"⏳ Esperá {error.retry_after:.1f} segundos antes de preguntar otra vez.")
    else:
        raise error


if not TOKEN:
    raise RuntimeError("Falta DISCORD_TOKEN en el archivo .env")
if not VOICE_SAMPLE.is_file():
    raise RuntimeError(f"No se encontró la muestra de voz: {VOICE_SAMPLE}")

bot.run(TOKEN)
