from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import numpy as np

pipeline = joblib.load("crop_loss_pipeline.pkl")
kmeans_model = joblib.load("kmeans_model.pkl")
kmeans_scaler = joblib.load("kmeans_scaler.pkl")

app = Flask(__name__)

# Read the exact categories learned by the fitted OneHotEncoder.
# This prevents inputs such as "wheat" / "goa" from being treated
# as unseen categories when the model was trained on "Wheat" / "Goa".
encoder = pipeline.named_steps["preprocessing"].named_transformers_["cat"]
crop_categories, season_categories, state_categories = encoder.categories_

CATEGORY_MAPS = {
    "Crop": {str(x).strip().casefold(): str(x) for x in crop_categories},
    "Season": {str(x).strip().casefold(): str(x) for x in season_categories},
    "State": {str(x).strip().casefold(): str(x) for x in state_categories},
}

def normalize_category(value, field):
    key = str(value).strip().casefold()
    return CATEGORY_MAPS[field].get(key)

@app.route("/")
def home():
    return render_template(
        "index.html",
        crops=list(crop_categories),
        seasons=list(season_categories),
        states=list(state_categories),
    )

@app.route("/predict", methods=["POST"])
def predict():
    try:
        crop_raw = request.form["Crop"]
        season_raw = request.form["Season"]
        state_raw = request.form["State"]

        crop = normalize_category(crop_raw, "Crop")
        season = normalize_category(season_raw, "Season")
        state = normalize_category(state_raw, "State")

        if crop is None:
            return jsonify({"success": False, "error": "Select a crop from the available dataset categories."}), 400
        if season is None:
            return jsonify({"success": False, "error": "Select a valid season."}), 400
        if state is None:
            return jsonify({"success": False, "error": "Select a state from the available dataset categories."}), 400

        crop_year = int(request.form["Crop_Year"])
        area = float(request.form["Area"])
        production = float(request.form["Production"])
        annual_rainfall = float(request.form["Annual_Rainfall"])
        fertilizer = float(request.form["Fertilizer"])
        pesticide = float(request.form["Pesticide"])

        if area <= 0:
            return jsonify({"success": False, "error": "Area must be greater than 0."}), 400
        if production < 0:
            return jsonify({"success": False, "error": "Production cannot be negative."}), 400
        if annual_rainfall < 0:
            return jsonify({"success": False, "error": "Rainfall cannot be negative."}), 400
        if fertilizer < 0:
            return jsonify({"success": False, "error": "Fertilizer cannot be negative."}), 400
        if pesticide < 0:
            return jsonify({"success": False, "error": "Pesticide cannot be negative."}), 400
        if crop_year < 1997 or crop_year > 2025:
            return jsonify({"success": False, "error": "Crop year must be between 1997 and 2025."}), 400

        # IMPORTANT: match the training notebook exactly.
        fertilizer_per_area = fertilizer / area + 1
        pesticide_per_area = pesticide / (area + 1)
        rainfall_per_production = annual_rainfall / (production + 1)
        rainfall_log = np.log1p(annual_rainfall)

        input_df = pd.DataFrame({
            "Crop": [crop],
            "Crop_Year": [crop_year],
            "Season": [season],
            "State": [state],
            "Area": [area],
            "Production": [production],
            "Annual_Rainfall": [annual_rainfall],
            "Fertilizer": [fertilizer],
            "Pesticide": [pesticide],
            "Rainfall_Log": [rainfall_log],
            "Fertilizer_per_Area": [fertilizer_per_area],
            "Pesticide_Per_Area": [pesticide_per_area],
            "Rainfall_Per_Production": [rainfall_per_production],
        })

        prediction = pipeline.predict(input_df)[0]
        probabilities = pipeline.predict_proba(input_df)[0]
        classes = pipeline.named_steps["model"].classes_

        probability_map = {
            label: round(float(prob) * 100, 2)
            for label, prob in zip(classes, probabilities)
        }

        cluster_input = input_df[[
            "Crop_Year",
            "Area",
            "Production",
            "Annual_Rainfall",
            "Fertilizer",
            "Pesticide",
            "Rainfall_Log",
            "Fertilizer_per_Area",
            "Pesticide_Per_Area",
            "Rainfall_Per_Production",
        ]]

        scaled_cluster_input = kmeans_scaler.transform(cluster_input)
        cluster_label = int(kmeans_model.predict(scaled_cluster_input)[0])

        return jsonify({
            "success": True,
            "prediction": prediction,
            "probabilities": probability_map,
            "cluster": cluster_label,
            "normalized_input": {
                "Crop": crop,
                "Season": season,
                "State": state,
            },
        })

    except ValueError:
        return jsonify({"success": False, "error": "Please enter valid numeric values."}), 400
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
