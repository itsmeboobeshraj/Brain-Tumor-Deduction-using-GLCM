from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
import os
import cv2
import sqlite3
from datetime import datetime
from src.predict import predict_image_with_heatmap
app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
def init_db():
    conn = sqlite3.connect("history.db")
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        image_path TEXT,
        result TEXT,
        confidence REAL,
        timestamp TEXT
    )
    """)

    conn.commit()
    conn.close()

init_db()
@app.route('/')
def home():
    return render_template('index.html') 

@app.route('/predict', methods=['POST'])
def predict_upload():
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No file uploaded"})

        file = request.files['image']

        if file.filename == "":
            return jsonify({"error": "Empty filename"})

        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)
        result, confidence, heatmap = predict_image_with_heatmap(file_path)
        heatmap_filename = "heatmap_" + file.filename
        heatmap_path = os.path.join(UPLOAD_FOLDER, heatmap_filename)

        cv2.imwrite(heatmap_path, heatmap)
        conn = sqlite3.connect("history.db")
        cursor = conn.cursor()

        cursor.execute("""
        INSERT INTO history (image_path, result, confidence, timestamp)
        VALUES (?, ?, ?, ?)
        """, (file.filename, result, float(confidence), datetime.now()))

        conn.commit()
        conn.close()
        return jsonify({
            "result": result,
            "confidence": float(confidence),
            "heatmap_url": f"/uploads/{heatmap_filename}"   # cleaner URL
        })

    except Exception as e:
        return jsonify({"error": str(e)})
@app.route('/uploads/<path:filename>')
def serve_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=True)