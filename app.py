import os
import asyncio
import edge_tts
import re
import uuid
import sys
from flask import Flask, render_template, request, jsonify
from textblob import TextBlob
import nltk

# --- NEW: IMPORT HUGGING FACE TRANSFORMERS ---
from transformers import pipeline

# NLTK Fix
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')

app = Flask(__name__)

# --- CONFIG ---
AUDIO_DIR = os.path.join("static", "audio")
os.makedirs(AUDIO_DIR, exist_ok=True)

# --- LOAD AI SUMMARIZER (Run once at startup) ---
print("Loading AI Summarizer... (This might take a moment)")
# using t5-small because it is fast and lightweight for laptops
summarizer = pipeline("summarization", model="t5-small") 
print("AI Summarizer Loaded!")

BOOKS = {
    "book1": {
        "id": "book1",
        "title": "The Silent Patient",
        "author": "Alex Michaelides",
        "cover": "https://images.unsplash.com/photo-1544947950-fa07a98d237f?auto=format&fit=crop&q=80&w=800",
        "color": "linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%)",
        "file": "library/book1.txt"
    },
    "book2": {
        "id": "book2",
        "title": "Atomic Habits",
        "author": "James Clear",
        "cover": "https://images.unsplash.com/photo-1589829085413-56de8ae18c73?auto=format&fit=crop&q=80&w=800",
        "color": "linear-gradient(135deg, #fccb90 0%, #d57eeb 100%)",
        "file": "library/book2.txt"
    },
    "book3": {
        "id": "book3",
        "title": "It Ends With Us",
        "author": "Colleen Hoover",
        # NEW COVER IMAGE:
        "cover": "https://images.unsplash.com/photo-1518621736915-f3b1c41bfd00?auto=format&fit=crop&q=80&w=800",
        "color": "linear-gradient(135deg, #e0c3fc 0%, #8ec5fc 100%)",
        "file": "library/book3.txt"
    }
}

def get_text_safe(book_id):
    try:
        path = BOOKS[book_id]['file']
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
    except Exception as e:
        print(f"Error reading file: {e}")
    return "Text content not found."

@app.route('/')
def index():
    return render_template('index.html', books=BOOKS, active=BOOKS['book1'])

@app.route('/get_book_data/<book_id>')
def get_book_data(book_id):
    book = BOOKS.get(book_id)
    if not book: return jsonify({"error": "Book not found"}), 404
    text = get_text_safe(book_id)
    return jsonify({
        "title": book['title'], "author": book['author'], 
        "cover": book['cover'], "color": book['color'], "text": text
    })

# --- UPDATED: TRUE AI SUMMARY GENERATION ---
@app.route('/analyze_insight', methods=['POST'])
def analyze_insight():
    try:
        text = request.json.get('text', '')
        if not text: return jsonify({"insight": "No text to analyze."})

        # Truncate text for the model (T5 works best with < 1024 tokens)
        # We take the first 2500 characters to get a good grasp of the intro
        input_text = "summarize: " + text[:2500] 

        # Generate Summary
        # min_length ensures it's not too short, max_length ensures it fits the box
        summary_output = summarizer(input_text, max_length=100, min_length=40, do_sample=False)
        
        # Clean up the text
        summary = summary_output[0]['summary_text']
        # Capitalize first letter if needed
        summary = summary[0].upper() + summary[1:]

        return jsonify({"insight": summary})
    except Exception as e:
        print(f"Insight Error: {e}")
        return jsonify({"insight": "Analysis unavailable. Focusing on audio stream."})

@app.route('/process_audio', methods=['POST'])
def process_audio():
    try:
        data = request.json
        full_text = data.get('text', '')
        if not full_text: return jsonify({"error": "No text provided"}), 400

        segments_raw = re.split(r'(".*?")', full_text)
        processed_segments = []
        
        async def generate_audio_files():
            for segment in segments_raw:
                if not segment.strip(): continue
                
                # Logic: Speed Analysis
                word_count = len(segment.split())
                speed = "+0%"
                if word_count > 25: speed = "-10%" 
                elif word_count < 8: speed = "+10%" 
                
                # Logic: Dual Voice
                voice = "en-US-GuyNeural"
                is_quote = False
                if segment.strip().startswith('"'):
                    voice = "en-US-AriaNeural"
                    is_quote = True
                
                filename = f"seg_{uuid.uuid4().hex[:8]}.mp3"
                filepath = os.path.join(AUDIO_DIR, filename)
                
                communicate = edge_tts.Communicate(segment, voice, rate=speed)
                await communicate.save(filepath)
                
                processed_segments.append({
                    "url": f"/static/audio/{filename}",
                    "text": segment,
                    "is_quote": is_quote,
                    "speed": speed
                })
            return processed_segments

        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            playlist = loop.run_until_complete(generate_audio_files())
            loop.close()
        except RuntimeError:
            playlist = asyncio.run(generate_audio_files())

        return jsonify({"playlist": playlist})

    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)