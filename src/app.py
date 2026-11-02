import os
import json
import numpy as np
from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS

# --- DYNAMIC PATH RESOLUTION ---
# This automatically finds the root 'biometric' folder, whether you run the script from root or inside src/
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(BASE_DIR, 'data')
VIZ_DIR = os.path.join(BASE_DIR, 'visualizations')
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(VIZ_DIR, exist_ok=True)

# --- IMPORT YOUR MODULES ---
from collector import process_biometric_data
from auth import KeystrokeEngine
from Visual import generate_live_visuals

# Initialize Flask with the dynamic template folder
app = Flask(__name__, template_folder=TEMPLATE_DIR)
CORS(app)

active_engine = None

@app.route('/')
def home():
    """Serves the frontend UI."""
    return render_template('index.html')

@app.route('/api/enroll', methods=['POST'])
def enroll_user():
    global active_engine
    raw_data = request.json
    if not raw_data:
        return jsonify({"status": "ERROR", "message": "No JSON payload provided."}), 400

    filepath = os.path.join(DATA_DIR, "temp_enrollment.json")
    with open(filepath, "w") as f:
        json.dump(raw_data, f)

    try:
        clean_matrix = process_biometric_data(filepath)
        if len(clean_matrix) == 0:
            return jsonify({"status": "ERROR", "message": "No valid attempts found. Did you use Backspace?"}), 400
            
        active_engine = KeystrokeEngine(clean_matrix)
        
        viz_path = os.path.join(VIZ_DIR, "live_keyprint.png")
        generate_live_visuals(active_engine.training_data, viz_path)
        
        return jsonify({
            "status": "SUCCESS", 
            "message": f"Successfully enrolled {len(clean_matrix)} valid attempts."
        })
    except Exception as e:
        return jsonify({"status": "ERROR", "message": str(e)}), 500

@app.route('/api/authenticate', methods=['POST'])
def authenticate_user():
    global active_engine
    if active_engine is None:
        return jsonify({"status": "ERROR", "message": "System not trained yet. Enroll first."}), 400

    raw_data = request.json
    if not raw_data:
        return jsonify({"status": "ERROR", "message": "No JSON payload provided."}), 400

    filepath = os.path.join(DATA_DIR, "temp_attempt.json")
    with open(filepath, "w") as f:
        json.dump(raw_data, f)

    try:
        clean_matrix = process_biometric_data(filepath)
        if len(clean_matrix) == 0:
            return jsonify({"status": "ERROR", "message": "Attempt corrupted (Backspace detected or bad timing)."}), 400

        attempt_vector = clean_matrix[0]
        is_genuine = active_engine.authenticate(attempt_vector)

        if is_genuine:
            viz_path = os.path.join(VIZ_DIR, "live_keyprint.png")
            generate_live_visuals(active_engine.training_data, viz_path)
            return jsonify({"status": "ACCEPTED", "message": "Typing rhythm verified. Profile adapted."})
        else:
            return jsonify({"status": "REJECTED", "message": "Anomaly detected. Access denied."})
    except Exception as e:
        return jsonify({"status": "ERROR", "message": str(e)}), 500

@app.route('/api/graph', methods=['GET'])
def get_graph():
    """Endpoint for the UI to fetch the latest generated key-print distribution graph."""
    filepath = os.path.join(VIZ_DIR, "live_keyprint.png")
    if os.path.exists(filepath):
        return send_file(filepath, mimetype='image/png')
    else:
        return jsonify({"status": "ERROR", "message": "Graph not generated yet."}), 404

if __name__ == '__main__':
    print(f"[SYSTEM] Base Directory Locked: {BASE_DIR}")
    print("[CONNECTOR] Starting Biometric API Server on http://localhost:5000...")
    app.run(debug=True, port=5000)