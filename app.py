from flask import Flask, render_template, request, jsonify
from pathlib import Path
from datetime import datetime
import sqlite3
import sys

from huggingface_hub import snapshot_download

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "history.db"
MODEL_ID = "CobuildX-AI/cbx-indim-sentiment-classifier-32M"
MODEL_DIR = BASE_DIR / "models" / "cbx-indim-sentiment-classifier-32M"

app = Flask(__name__)

# --------------------------------------------------
# LOAD THE MODEL USING ITS OFFICIAL LOADER
# --------------------------------------------------

def load_sentiment_model():
    print("Preparing the multilingual sentiment model...")
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)

    # Download only the files required by the model's official
    # cbx_sentiment.py implementation. This is done once; later
    # launches reuse the local files.
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(MODEL_DIR),
        allow_patterns=[
            "cbx_sentiment.py",
            "cbx_config.json",
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
            "merges.txt",
            "NOTICE",
            "LICENSE",
        ],
    )

    # The model repository supplies its own classifier implementation.
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))

    from cbx_sentiment import SentimentClassifier

    classifier = SentimentClassifier(str(MODEL_DIR), device="cpu")

    expected = {"positive", "negative", "neutral"}
    actual = {label.lower() for label in classifier.labels}

    if actual != expected:
        raise RuntimeError(
            "Unexpected model labels. Expected Positive, Negative and "
            f"Neutral, but the model provides: {classifier.labels}"
        )

    print("Model loaded with labels:", classifier.labels)
    print("Model is ready.")
    return classifier


analyzer = load_sentiment_model()

# Quick startup check (English, Hindi and Bengali)
for sample in [
    "I absolutely love this product!",
    "यह फिल्म बहुत अच्छी है।",
    "এই সিনেমাটি খুব ভালো।",
]:
    result = analyzer.classify(sample)
    print("MODEL TEST:", sample, "=>", result["label"], result["scores"])


# --------------------------------------------------
# DATABASE
# --------------------------------------------------

def get_db():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    connection = get_db()
    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                confidence REAL NOT NULL,
                positive REAL NOT NULL,
                negative REAL NOT NULL,
                neutral REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        connection.commit()
    finally:
        connection.close()


init_db()


# --------------------------------------------------
# SENTIMENT PROCESSING
# --------------------------------------------------

def get_sentiment_scores(text):
    result = analyzer.classify(text)

    raw_scores = result.get("scores", {})
    required_labels = ("positive", "negative", "neutral")

    if not all(label in raw_scores for label in required_labels):
        raise RuntimeError(
            f"The model did not return all three sentiment scores: {raw_scores}"
        )

    # The official classifier returns probabilities from 0 to 1.
    percentages = {
        label: float(raw_scores[label]) * 100
        for label in required_labels
    }

    sentiment = str(result["label"]).lower()

    if sentiment not in required_labels:
        raise RuntimeError(f"Unexpected sentiment label: {sentiment}")

    confidence = percentages[sentiment]

    return sentiment, percentages, confidence


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# ANALYZE TEXT
# --------------------------------------------------

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "Please enter some text."}), 400

    # The supplied HTML textarea has maxlength=5000.
    if len(text) > 5000:
        return jsonify({
            "error": "Text is too long. Maximum 5,000 characters."
        }), 400

    connection = None

    try:
        sentiment, scores, confidence = get_sentiment_scores(text)

        connection = get_db()
        connection.execute("""
            INSERT INTO history
            (text, sentiment, confidence, positive, negative, neutral, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            text,
            sentiment.capitalize(),
            confidence,
            scores["positive"],
            scores["negative"],
            scores["neutral"],
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ))
        connection.commit()

        return jsonify({
            "sentiment": sentiment.capitalize(),
            "positive": round(scores["positive"], 2),
            "negative": round(scores["negative"], 2),
            "neutral": round(scores["neutral"], 2),
            "confidence": round(confidence, 2),
        })

    except Exception as error:
        print("Analysis error:", repr(error))
        return jsonify({
            "error": "Analysis failed. Check the Flask terminal for details."
        }), 500

    finally:
        if connection is not None:
            connection.close()


# --------------------------------------------------
# GET HISTORY
# --------------------------------------------------

@app.route("/history", methods=["GET"])
def history():
    connection = get_db()
    try:
        rows = connection.execute("""
            SELECT id, text, sentiment, confidence, created_at
            FROM history
            ORDER BY id DESC
        """).fetchall()

        return jsonify([dict(row) for row in rows])
    finally:
        connection.close()


# --------------------------------------------------
# CLEAR HISTORY
# --------------------------------------------------

@app.route("/history/clear", methods=["DELETE"])
def clear_history():
    connection = get_db()
    try:
        connection.execute("DELETE FROM history")
        connection.commit()
        return jsonify({"message": "History cleared successfully."})
    finally:
        connection.close()


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    # Disable the reloader so the large model is not loaded twice.
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False,
    )
