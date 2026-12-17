# AutoValueAT

AutoValueAT estimates used-car asking prices in Austria. The data preparation step keeps only Austrian listings. Training uses car age, mileage, horsepower, make, model, fuel type, transmission, seller type and seller city.

## Run with Docker

With Docker running, start both services from the project root:

```sh
docker compose up --build -d
```

Open the [price estimator](http://localhost:8501) or [interactive API docs](http://localhost:8000/docs). The image includes the saved model; no dataset download or training is needed. After replacing the model, rerun the same command to rebuild. Stop both services with `docker compose down`.

## Deploy on Render

Use one Docker web service with the repository's `Dockerfile`. Leave **Docker Command** empty so the image runs `autovalueat.web:app` on Render's `PORT`. Leave `API_URL` unset so the form calls the API inside the same container. Use `/_stcore/health` for the health check.

The public root `/` serves Streamlit. FastAPI serves `POST /predict` and `/docs` on the same port. To test that setup locally, run

```sh
docker build -t autovalueat:local .
docker run --rm -e PORT=10000 -p 127.0.0.1:10000:10000 autovalueat:local
```

Open [the combined app](http://127.0.0.1:10000). Docker Compose still runs the API and form as separate services.

## Train the model

From the project environment, run `python -m autovalueat.extract` if `data/raw/cars.parquet` is missing. Then run

```sh
python -m autovalueat.transform
python -m autovalueat.train
```

Training selects the model with the lowest mean absolute error across five validation folds. It saves the fitted pipeline to `models/model.joblib` and writes [test metrics](reports/metrics.json) and a [model comparison](reports/model_comparison.csv).

## Estimate a price

The Austrian sample covers only nine makes. Nissan and Mercedes-Benz account for 1,600 of the 2,237 listings. Estimates for makes missing from the sample, such as BMW, are unreliable.

```sh
python -m autovalueat.predict --make Nissan --model Qashqai --year 2018 --mileage 120000 --power 131 --fuel diesel --transmission automatik --seller-type dealer --seller-city Graz
```

For the web form, start the API with `python -m uvicorn autovalueat.api:app` and run `python -m streamlit run app.py` in a second terminal.
