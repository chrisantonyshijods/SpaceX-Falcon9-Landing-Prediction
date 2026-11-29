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
| `Complete the Data Collection API Lab.ipynb` | Retrieves and structures Falcon 9 launch data via the SpaceX REST API. |
| `Complete the Data Collection with Web Scraping lab.ipynb` | Scrapes historical launch tables from Wikipedia and exports clean CSV data. |
| `Data Wrangling.ipynb` | Handles missing values, data filtering, and binary target label creation. |
| `Complete the EDA with SQL.ipynb` | Executes SQL queries to explore payload, booster, and landing outcome patterns. |
| `EDA with Visualization.ipynb` | Performs visual exploratory analysis and prepares one-hot encoded features. |
| `Interactive Visual Analytics with Folium lab.ipynb` | Creates interactive geospatial maps of launch sites and success/failure markers. |
| `Build an Interactive Dashboard with Plotly Dash.py` | Python script running an interactive Plotly Dash web app for payload and site analytics. |
| `Complete the Machine Learning Prediction lab.ipynb` | Builds, tunes, and compares classification models (Logistic Regression, SVM, Decision Tree, KNN). |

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
   git clone https://github.com/tfuyappinbout/IBM-Presentation.git
   cd IBM-Presentation
   ```

2. **Install dependencies:**
   ```bash
   pip install pandas numpy requests beautifulsoup4 matplotlib seaborn folium dash plotly scikit-learn
   ```

3. **Run the Plotly Dash interactive dashboard:**
   ```bash
   python "Build an Interactive Dashboard with Plotly Dash.py"
   ```
   Open the local URL displayed in your terminal (typically `http://127.0.0.1:8050/`) in your browser.

---

## Author

**Chris Antony Shijo**  
B.Tech in Data Science & Artificial Intelligence — CHRIST (Deemed to be University), Bangalore  
[GitHub](https://github.com/tfuyappinbout) | [Email](mailto:chris.anto.shijo@gmail.com)