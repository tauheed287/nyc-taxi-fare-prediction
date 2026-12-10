from flask import Flask, jsonify, render_template, request

from prediction3 import TaxiFareModel

app = Flask(__name__)
model = TaxiFareModel("xgboost")   # loaded once at start-up; run `python prediction3.py` first


@app.route("/")
def index():
    return render_template("get_map_data2.html")


@app.route("/predict", methods=["POST"])
def predict():
    trip = {
        "pickup_datetime": request.form["Pickup_Datetime"],
        "pickup_longitude": float(request.form["Pickup_Longitude"]),
        "pickup_latitude": float(request.form["Pickup_Latitude"]),
        "dropoff_longitude": float(request.form["Dropoff_Longitude"]),
        "dropoff_latitude": float(request.form["Dropoff_Latitude"]),
        "passenger_count": int(request.form["Passenger_Count"]),
    }
    return jsonify(round(model.predict_func(trip), 2))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8080)
