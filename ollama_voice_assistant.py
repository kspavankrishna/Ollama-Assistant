import pyttsx3
import sounddevice as sd
import numpy as np
import whisper
import requests
import queue
import time

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "phi3"  # or 'mistral', 'dolphin3', etc.

engine = pyttsx3.init()
q = queue.Queue()
samplerate = 16000
duration = 5  # seconds
model = whisper.load_model("base")  # choose 'tiny', 'base', or 'small'

WAKE_WORD = "hey assistant"

def speak(text):
    engine.say(text)
    engine.runAndWait()

def record_audio(seconds=5):
    print("🎤 Listening...")
    recording = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=1, dtype='float32')
    sd.wait()
    return np.squeeze(recording)

def transcribe(audio):
    audio_np = (audio * 32767).astype(np.int16)
    result = model.transcribe(audio_np, fp16=False)
    return result["text"].strip().lower()

def ask_ollama(prompt):
    print(f"🧠 Prompt: {prompt}")
    headers = {"Content-Type": "application/json"}
    instruction = "Respond in 1-2 short lines. Be direct. No greetings or filler language."
    payload = {
        "model": MODEL_NAME,
        "prompt": f"{instruction}\n\n{prompt}",
        "stream": False
    }
    try:
        res = requests.post(OLLAMA_URL, json=payload, headers=headers)
        return res.json().get("response", "[No response]")
    except Exception as e:
        return f"Error: {e}"

def main():
    print("🟢 Waiting for hotword... Say 'Hey Assistant' to start.")
    while True:
        # Step 1: Wait for hotword
        audio = record_audio(3)
        text = transcribe(audio)
        print(f"You said (hotword check): {text}")
        if WAKE_WORD in text:
            print("✅ Hotword detected. You may now speak your command.")
            speak("I'm listening.")
            time.sleep(0.5)
            # Step 2: Listen for actual command
            audio = record_audio(duration)
            command = transcribe(audio)
            print(f"📥 Command: {command}")
            if command:
                response = ask_ollama(command)
                print(f"📤 Ollama: {response}")
                speak(response)
            print("🟢 Waiting for next hotword...")

if __name__ == "__main__":
    main()