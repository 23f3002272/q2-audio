import os
from flask import Flask, request, jsonify
import base64
import librosa
import numpy as np
from io import BytesIO
from scipy import stats

app = Flask(__name__)

@app.route('/analyze', methods=['POST'])
def analyze_audio():
    try:
        # 1. Get the data
        content = request.get_json()
        if not content or 'audio_base64' not in content:
            return jsonify({"error": "No audio data provided"}), 400
            
        audio_b64 = content.get('audio_base64')
        
        # 2. Decode Base64 to raw bytes
        audio_bytes = base64.b64decode(audio_b64)
        
        # 3. Load audio with librosa
        # y is the audio time series (the numbers we analyze)
        y, sr = librosa.load(BytesIO(audio_bytes))
        
        # 4. Calculate Statistics
        rows = len(y)
        mean_val = float(np.mean(y))
        std_val = float(np.std(y))
        var_val = float(np.var(y))
        min_val = float(np.min(y))
        max_val = float(np.max(y))
        median_val = float(np.median(y))
        range_val = max_val - min_val
        
        # Mode calculation (using scipy)
        mode_result = stats.mode(y)
        mode_val = float(mode_result.mode)

        # 5. Construct the required JSON
        response = {
            "rows": rows,
            "columns": [],
            "mean": {"value": mean_val},
            "std": {"value": std_val},
            "variance": {"value": var_val},
            "min": {"value": min_val},
            "max": {"value": max_val},
            "median": {"value": median_val},
            "mode": {"value": mode_val},
            "range": {"value": range_val},
            "allowed_values": {},
            "value_range": {},
            "correlation": []
        }
        
        return jsonify(response)

    except Exception as e:
        # Return error details for debugging if needed
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Render sets the PORT environment variable
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
