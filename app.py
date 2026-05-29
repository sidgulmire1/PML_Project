from flask import Flask, render_template, request

import pandas as pd
import joblib
import numpy as np




pipeline = joblib.load(
    'crop_loss_pipeline.pkl'
)

kmeans_model = joblib.load(
    'kmeans_model.pkl'
)

kmeans_scaler = joblib.load(
    'kmeans_scaler.pkl'
)




app = Flask(__name__)




@app.route('/')
def home():

    return render_template('index.html')




@app.route('/predict', methods=['POST'])
def predict():


    crop = request.form['Crop']

    crop_year = int(
        request.form['Crop_Year']
    )

    season = request.form['Season']

    state = request.form['State']

    area = float(
        request.form['Area']
    )

    production = float(
        request.form['Production']
    )

    annual_rainfall = float(
        request.form['Annual_Rainfall']
    )

    fertilizer = float(
        request.form['Fertilizer']
    )

    pesticide = float(
        request.form['Pesticide']
    )




    if area <= 0:

        return "Area must be greater than 0"


    if production < 0:

        return "Production cannot be negative"


    if annual_rainfall < 0:

        return "Rainfall cannot be negative"


    if fertilizer < 0:

        return "Fertilizer cannot be negative"


    if pesticide < 0:

        return "Pesticide cannot be negative"


    if crop_year < 1997 or crop_year > 2025:

        return "Invalid Crop Year"





    fertilizer_per_area = (
        fertilizer / (area + 1)
    )

    pesticide_per_area = (
        pesticide / (area + 1)
    )

    rainfall_per_production = (
        annual_rainfall / (production + 1)
    )

    rainfall_log = np.log1p(
        annual_rainfall
    )





    input_df = pd.DataFrame({

        'Crop': [crop],

        'Crop_Year': [crop_year],

        'Season': [season],

        'State': [state],

        'Area': [area],

        'Production': [production],

        'Annual_Rainfall': [annual_rainfall],

        'Fertilizer': [fertilizer],

        'Pesticide': [pesticide],

        'Fertilizer_per_Area': [
            fertilizer_per_area
        ],

        'Pesticide_Per_Area': [
            pesticide_per_area
        ],

        'Rainfall_Per_Production': [
            rainfall_per_production
        ],

        'Rainfall_Log': [
            rainfall_log
        ]

    })





    prediction = pipeline.predict(
        input_df
    )[0]


    probabilities = pipeline.predict_proba(
        input_df
    )[0]


    confidence = round(

        max(probabilities) * 100,

        2

    )





    cluster_input = input_df[[

    'Crop_Year',

    'Area',

    'Production',

    'Annual_Rainfall',

    'Fertilizer',

    'Pesticide',

    'Rainfall_Log',

    'Fertilizer_per_Area',

    'Pesticide_Per_Area',

    'Rainfall_Per_Production'

]]


    scaled_cluster_input = kmeans_scaler.transform(
        cluster_input
    )


    cluster_label = kmeans_model.predict(
        scaled_cluster_input
    )[0]




    return render_template(

        'result.html',

        prediction=prediction,

        confidence=confidence,

        cluster=cluster_label

    )



if __name__ == '__main__':

    app.run(debug=True)