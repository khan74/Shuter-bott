import torchaudio_soundfile_patch  # noqa: F401 — before Coqui TTS (torchaudio.load → soundfile)

import discord
from discord.ext import commands
import yt_dlp
import os
from pathlib import Path
from dotenv import load_dotenv
import asyncio
import traceback
import torch
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsArgs, XttsAudioConfig
from TTS.config.shared_configs import BaseDatasetConfig
from TTS.api import TTS
import uuid
import discord

discord.VoiceClient.wsapi_version = 10 

# Load token from .env next to this file (not inside .venv — that folder gets recreated)
load_dotenv(Path(__file__).resolve().parent / ".env")
TOKEN = os.getenv("DISCORD_TOKEN")

# Set up bot
intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix='!', intents=intents)

# FFmpeg and YT-DLP options
FFMPEG_OPTIONS = {
    'before_options': '-reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 5',
    'options': '-vn'
}
YDL_OPTIONS = {
    'format': 'bestaudio',
    'noplaylist': 'True'
}

@bot.event
async def on_ready():
    print(f'✅ Logged in as {bot.user}')

@bot.command()
async def join(ctx):
    if ctx.author.voice:
        await ctx.author.voice.channel.connect()
        await ctx.send("🎧 Joined your voice channel!")
    else:
        await ctx.send("❌ You must be in a voice channel to use this command.")

@bot.command()
async def play(ctx, url):
    if not ctx.voice_client:
        if ctx.author.voice:
            await ctx.author.voice.channel.connect()
        else:
            await ctx.send("❌ You must be in a voice channel to play audio.")
            return

    with yt_dlp.YoutubeDL(YDL_OPTIONS) as ydl:
        info = ydl.extract_info(url, download=False)
        audio_url = info['url']

    ctx.voice_client.stop()
    ctx.voice_client.play(discord.FFmpegPCMAudio(audio_url, **FFMPEG_OPTIONS))
    await ctx.send(f"▶️ Now playing: {info['title']}")

@bot.command()
async def leave(ctx):
    if ctx.voice_client:
        await ctx.voice_client.disconnect()
        await ctx.send("👋 Disconnected from voice channel.")
    else:
        await ctx.send("❌ I'm not connected to any voice channel.")

@bot.command()
async def stop(ctx):
    if ctx.voice_client:
        ctx.voice_client.stop()
        await ctx.send("⏹ Playback stopped.")

@bot.command()
async def scream(ctx):
    """Plays scream sound."""
    if not ctx.voice_client:
        if ctx.author.voice:
            await ctx.author.voice.channel.connect()
        else:
            await ctx.send("❌ You're not in a voice channel!")
            return

    sound_path = "sounds/scream_panic.wav"  # Make sure this path matches your file

    ctx.voice_client.stop()
    ctx.voice_client.play(discord.FFmpegPCMAudio(sound_path))

@bot.command()
async def knock(ctx):
    """Plays knocking sound at higher volume."""
    if not ctx.voice_client:
        if ctx.author.voice:
            await ctx.author.voice.channel.connect()
        else:
            await ctx.send("❌ You're not in a voice channel!")
            return

    sound_path = "sounds/knock.wav"

    ctx.voice_client.stop()
    try:
        ctx.voice_client.play(discord.FFmpegPCMAudio(sound_path))
        await ctx.send("🚪 *Knock knock...*")
    except Exception as e:
        await ctx.send(f"❌ Failed to play sound: `{e}`")
        print(f"Error playing knock: {e}")

# ---- PyTorch 2.6+: torch.load defaults to weights_only; XTTS checkpoint needs these classes ----
torch.serialization.add_safe_globals([XttsConfig, XttsAudioConfig, BaseDatasetConfig, XttsArgs])

# Ruta a tu muestra de voz (acento argentino)
VOICE_SAMPLE = "shuter voz base/shuter base para clon.wav"

# Cargar modelo una sola vez al iniciar el bot
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
print(f"🎤 Cargando modelo TTS: {MODEL_NAME}")
tts_model = TTS(MODEL_NAME)

async def generate_tts_audio(text, file_path):
    """Genera audio con Coqui TTS en un hilo separado."""
    await asyncio.to_thread(
        tts_model.tts_to_file,
        text=text,
        file_path=file_path,
        speaker_wav=VOICE_SAMPLE,
        language="es"
    )

@bot.command()
async def say(ctx, *, text: str):
    """Genera y reproduce texto con voz clonada"""
    if not ctx.voice_client:
        if ctx.author.voice:
            await ctx.author.voice.channel.connect()
        else:
            await ctx.send("❌ El bot no está en un canal de voz, y vos tampoco. Conectate o hacelo entrar primero.")
            return

    temp_filename = f"temp_{uuid.uuid4().hex}.wav"
    await ctx.send(f"🗣 Generando audio para: '{text}'...")

    try:
        tts_model.tts_to_file(
            text=text,
            file_path=temp_filename,
            speaker_wav=VOICE_SAMPLE,
            language="es",
            speed=0.7,        # Slightly faster speaking
            temperature=0.95   # Adds variation/emotion
        )

        # Reproducir audio
        ctx.voice_client.stop()
        ctx.voice_client.play(
            discord.FFmpegPCMAudio(temp_filename),
            after=lambda e: cleanup_file(temp_filename)
        )

    except Exception as e:
        traceback.print_exc()
        msg = str(e)
        if len(msg) > 1800:
            msg = msg[:1800] + "…"
        await ctx.send(f"❌ Error generando audio: {msg}")

def cleanup_file(path):
    try:
        os.remove(path)
        print(f"🗑 Archivo eliminado: {path}")
    except Exception as e:
        print(f"⚠ No se pudo eliminar {path}: {e}")

# Run the bot
bot.run(TOKEN)