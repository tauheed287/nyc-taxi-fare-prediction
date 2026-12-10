# New York City Taxi Fare Prediction

B.Tech project in Computer Engineering, Zakir Husain College of Engineering and Technology, Aligarh Muslim
University (2018-19). Team project with [Hamza Aqeel](https://github.com/Hmz9343), supervised by Mr. Faisal Alam.

The project predicts the fare of a New York City taxi trip from its pickup time, pickup and drop-off
coordinates and passenger count. A small Flask web app lets a user choose the pickup and drop-off points on a
map and returns the predicted fare.

## Data

[New York City Taxi Fare Prediction](https://www.kaggle.com/c/new-york-city-taxi-fare-prediction) (Kaggle):
about 55 million trips. Download `train.csv` and place it in a `data/` folder.

## Method

- **Cleaning:** remove missing values, non-positive or extreme fares, trips with 0 or more than 6 passengers,
  and coordinates outside New York City.
- **Features:** trip distance (haversine formula), absolute latitude and longitude differences, pickup hour,
  day, month, year and day of the week.
- **Models:** linear regression, random forest and XGBoost, evaluated on a held-out 20% test split with
  root mean squared error (RMSE) in dollars.

## Results

Test RMSE reported in the original project:

| Model | Test RMSE |
|---|---|
| Linear regression | $6.13 |
| Random forest | $2.78 |
| XGBoost | $2.49 |

Running `prediction3.py` prints the RMSE of the current code and saves it to `models/results.json`.
Values depend on the number of rows used.

## How to run

```bash
pip install -r requirements.txt
python prediction3.py --rows 500000   # train, evaluate and save the models in models/
python server2.py                      # start the web app
```

Then open http://127.0.0.1:8080 in a browser.

## Files

- `prediction3.py`: data cleaning, feature engineering, training, evaluation and prediction
- `server2.py`: Flask web app
- `templates/`: map page of the web app
