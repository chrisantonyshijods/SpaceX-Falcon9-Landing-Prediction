# SpaceX Falcon 9 First-Stage Landing Prediction

An end-to-end data science and machine learning project predicting whether the SpaceX Falcon 9 first stage will land successfully. Estimating first-stage reusability helps determine launch costs and provides competitive insights for commercial spaceflight.

---

## Project Overview

This project follows a complete data science lifecycle—from raw data collection to predictive modeling and interactive visual analytics:

1. **Data Collection (REST API & Web Scraping):** Fetched historical Falcon 9 launch data from the SpaceX REST API and scraped supplemental launch records from Wikipedia using `BeautifulSoup`.
2. **Data Wrangling & Feature Engineering:** Cleaned missing values, filtered single-booster Falcon 9 launches, and encoded categorical launch outcomes into binary classification labels.
3. **Exploratory Data Analysis (SQL & Visualization):** Queried launch trends using SQL (`SQLite`) and visualized relationships between payload mass, orbit type, launch site, and landing success using `Matplotlib` and `Seaborn`.
4. **Interactive Geospatial Analytics:** Built interactive maps with `Folium` to analyze launch site proximity to coastlines, railways, highways, and cities.
5. **Interactive Dashboard:** Developed a web dashboard using `Plotly Dash` allowing users to filter launch success rates by launch site and payload mass range.
6. **Machine Learning Classification:** Trained, tuned (`GridSearchCV`), and evaluated four classification algorithms—Logistic Regression, Support Vector Machine (SVM), Decision Tree, and K-Nearest Neighbors (KNN)—to predict first-stage landing outcomes.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `01_data_collection_api.ipynb` | Retrieves and structures Falcon 9 launch data via the SpaceX REST API. |
| `02_data_collection_web_scraping.ipynb` | Scrapes historical launch tables from Wikipedia and exports clean CSV data. |
| `03_data_wrangling.ipynb` | Handles missing values, data filtering, and binary target label creation. |
| `04_eda_sql.ipynb` | Executes SQL queries to explore payload, booster, and landing outcome patterns. |
| `05_eda_visualization.ipynb` | Performs visual exploratory analysis and prepares one-hot encoded features. |
| `06_geospatial_analytics_folium.ipynb` | Creates interactive geospatial maps of launch sites and success/failure markers. |
| `07_interactive_dashboard_dash.py` | Python script running an interactive Plotly Dash web app for payload and site analytics. |
| `08_machine_learning_prediction.ipynb` | Builds, tunes, and compares classification models (Logistic Regression, SVM, Decision Tree, KNN). |

---

## Tech Stack

* **Languages:** Python, SQL
* **Data Manipulation:** Pandas, NumPy
* **Data Collection:** Requests (REST API), BeautifulSoup
* **Visualization & Dashboards:** Matplotlib, Seaborn, Folium, Plotly Dash
* **Machine Learning:** Scikit-learn

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/chrisantonyshijods/SpaceX-Falcon9-Landing-Prediction.git](https://github.com/chrisantonyshijods/SpaceX-Falcon9-Landing-Prediction.git)
   cd SpaceX-Falcon9-Landing-Prediction
