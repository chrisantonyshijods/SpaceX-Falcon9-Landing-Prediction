# SpaceX Falcon 9 First-Stage Landing Prediction

An end-to-end data science project that predicts whether a SpaceX Falcon 9 first stage will land successfully. Landing and reusing the first stage is what makes a Falcon 9 launch cheaper, so a reliable landing forecast says a lot about launch cost and about what a competing launch provider is up against.

The project runs the full data science lifecycle: data collection, wrangling, SQL and visual exploration, geospatial analysis, machine-learning classification, and two interactive 3D dashboards you can run on your own machine.

---

## Highlights

- **90 Falcon 9 launches** collected from the SpaceX REST API and Wikipedia and wrangled into one table. **66.7%** of them landed.
- **Four classifiers** (Logistic Regression, SVM, Decision Tree, KNN) tuned with 10-fold `GridSearchCV`. The decision tree has the best cross-validated accuracy (**87.7%**). All four score **83.3%** on the 18 held-out launches.
- **Two interactive Dash dashboards**, both with 3D charts and a landing estimator:
  - a scroll-driven 3D terrain page where a line-art booster lands on a summit (`07_interactive_dashboard_dash_v1.py`)
  - a dark chrome-and-lime page with a 3D rocket, planets and case studies (`07_interactive_dashboard_dash_v2.py`)

---

## Project Overview

| Step | What happens | Notebook / file |
| :--- | :--- | :--- |
| 1. Data collection (REST API) | Falcon 9 launch data pulled from the SpaceX REST API, with a static JSON fallback when the live API is unavailable. | `01_data_collection_api.ipynb` |
| 2. Data collection (web scraping) | The Falcon 9 launch list on Wikipedia parsed with `BeautifulSoup` (29 tables found) and exported to CSV. | `02_data_collection_web_scraping.ipynb` |
| 3. Data wrangling | Missing values handled, Falcon 9 launches filtered, landing outcomes converted to a 0/1 `Class` label. | `03_data_wrangling.ipynb` |
| 4. EDA with SQL | SQLite queries over the launch table: sites, payloads, boosters, mission and landing outcomes. | `04_eda_sql.ipynb` |
| 5. EDA with visualization | Payload, orbit, launch site and flight number against landing outcome; categorical features one-hot encoded. | `05_eda_visualization.ipynb` |
| 6. Geospatial analytics | Folium maps of the launch sites with green and red markers for landed and failed launches, plus proximity to coastline, railway, highway and city. | `06_geospatial_analytics_folium.ipynb` |
| 7. Interactive dashboards | Plotly Dash apps with site and payload filters, pie, scatter and 3D charts, and a landing estimator. | `07_interactive_dashboard_dash_v1.py`, `07_interactive_dashboard_dash_v2.py` |
| 8. Machine learning | Four classifiers scaled, split 80/20 (fixed seed), tuned with `GridSearchCV` (10 folds) and compared on held-out launches. | `08_machine_learning_prediction.ipynb` |

---

## Results

### Classification models

Features were standardised with `StandardScaler` and split 80/20 (`random_state=2`), leaving **18 launches** for testing.

| Model | Best hyperparameters | 10-fold CV accuracy | Test accuracy (18 launches) |
| :--- | :--- | :---: | :---: |
| Logistic Regression | C = 0.01, solver = lbfgs | 84.6% | 83.3% |
| Support Vector Machine | kernel = sigmoid, C = 1, gamma ≈ 0.032 | 84.8% | 83.3% |
| **Decision Tree** | criterion = gini, max depth = 2, max features = sqrt, min samples leaf = 2, min samples split = 10 | **87.7%** | 83.3% |
| K-Nearest Neighbors | 10 neighbors, p = 1 (Manhattan distance) | 84.8% | 83.3% |

> With only 18 test launches, a single launch is worth 5.6 percentage points, so the four models cannot be separated on the test set. Cross-validation on the training split is the more informative comparison.

### Findings from the data

- **66.7%** of the 90 wrangled launches had a successful landing.
- **99 of 101** missions ended in success (one failed in flight, one had an unclear payload status).
- The first successful ground-pad landing was on **22 December 2015**.
- Boosters launched for **NASA (CRS)** carried **45,596 kg** in total, and the average payload on the **F9 v1.1** booster was **2,928.4 kg**.
- Launches by site: **CCAFS SLC 40** 55, **KSC LC 39A** 22, **VAFB SLC 4E** 13.
- Most common orbits: **GTO** 27, **ISS** 21, **VLEO** 14, then PO 9, LEO 7, SSO 5, MEO 3.
- Landing outcomes between 2010-06-04 and 2017-03-20: no attempt 10, drone-ship success 5, drone-ship failure 5, ground-pad success 3, controlled ocean 3, uncontrolled ocean 2, parachute failure 2.

---

## Interactive Dashboards

There are two standalone dashboards built on the same data and the same logic. They differ in look and in the extra content around the charts. Pick whichever you prefer; you only need one.

### Features shared by both

- **Launch-site filter** and **payload range slider** (0 to 10,000 kg)
- **KPI strip**: launches, landings, success rate, heaviest payload
- **Success pie chart**: total landings by site, or success vs failure for one site
- **Payload vs outcome scatter**, coloured by booster version
- **3D launch telemetry**: every launch is a rocket rising off the floor, with height = payload
- **3D landing towers**: successes and failures stacked per launch site and booster version
- **3D model comparison**: cross-validated and test accuracy of the four classifiers
- **Landing estimator**: enter a payload, launch site and booster version and get the landing rate of the 7 most similar launches in the dataset (a nearest-neighbour lookup, not the tuned notebook model)

### `07_interactive_dashboard_dash_v1.py` — Contour style

A near-black page with a single orange accent. A scroll-driven 3D terrain of iso-lines sits behind everything, and a line-art Falcon 9 lands on its summit as you scroll.

- Live HUD (latitude, longitude, site, launches, landed, view, status) that moves between the four launch sites as you scroll
- Three layer switches (landing rate, heavy lift, modern boosters) that redraw the terrain and re-rank the launch sites
- A 3D landing-rate terrain (flight number × payload) and notebook charts: launches by orbit and landing outcomes

### `07_interactive_dashboard_dash_v2.py` — Kai style

A dark chrome-and-lime page built around 3D figures.

- A chrome Falcon 9 first stage landing over a planet, with exhaust particles
- Three chrome objects for the three layers of the project (data pipeline, exploration, prediction), each with a rim glow, dissolving debris and orbit rings
- A full-width planet band, three case studies that open as dialogs, and a landed rocket in the contact section
- Interactive details: headings that decode as they scroll in, a custom cursor, a glitch-style preview of each case study, and a click-to-copy repository address

---

## How to Run

### 1. Clone the repository

Clone into a user-writable folder such as `Downloads` (avoid `C:\WINDOWS\system32`, which raises `Permission denied`), then enter the project directory:

```powershell
cd "$env:USERPROFILE\Downloads"
git clone https://github.com/chrisantonyshijods/SpaceX-Falcon9-Landing-Prediction.git
cd SpaceX-Falcon9-Landing-Prediction
```

### 2. Create an environment and install the dashboard dependencies

Python 3.10 or newer is recommended (the dashboards were tested on Python 3.12 with Dash 4.5).

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows (PowerShell or cmd)
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Then install:

```bash
pip install dash pandas plotly numpy
```

### 3. Launch a dashboard

`spacex_launch_dash.csv` must be in the folder you run the command from, because the apps load it by file name.

```bash
# Contour style
python 07_interactive_dashboard_dash_v1.py

# Kai style
python 07_interactive_dashboard_dash_v2.py
```

On Windows, if `python` is not recognised, use `py` instead (for example `07_interactive_dashboard_dash_v1.py`).

Then open **http://127.0.0.1:8050** in your browser. Press `Ctrl+C` in the terminal to stop the server.

Both apps use port 8050, so run one at a time. To run both together, change the last line of one file to `app.run(debug=True, port=8051)`.

### 4. Run the notebooks (optional)

```bash
pip install jupyter scikit-learn matplotlib seaborn folium beautifulsoup4 requests lxml
```

The SQL notebook also needs a `%sql` magic extension (`jupysql` or `ipython-sql`). Then open the notebooks in order, `01` to `06` and `08`:

```bash
jupyter notebook
```

### Troubleshooting

| Problem | Fix |
| :--- | :--- |
| `FileNotFoundError: spacex_launch_dash.csv` | Run the command from the folder that contains the CSV. |
| The 3D terrain, rocket or planets do not appear | The pages load three.js from a CDN, so they need an internet connection and a browser with WebGL and hardware acceleration enabled. |
| Fonts look plain | The fonts load from Google Fonts. Without internet the pages fall back to system fonts. |
| Animation feels heavy | Close other GPU-heavy tabs and keep hardware acceleration on. Both pages also respect your system's "reduce motion" setting. |
| `Address already in use` | Another app is on port 8050. Stop it, or use a different port as shown above. |
| Dropdown or slider looks unstyled | The pages style both older (2.x/3.x) and newer (3.3+/4) Dash class names. Check your version with `pip show dash` and update if it is older than 2.0. |

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `01_data_collection_api.ipynb` | Retrieves and structures Falcon 9 launch data via the SpaceX REST API. |
| `02_data_collection_web_scraping.ipynb` | Scrapes historical launch tables from Wikipedia and exports clean CSV data. |
| `03_data_wrangling.ipynb` | Handles missing values, filters launches and creates the binary landing label. |
| `04_eda_sql.ipynb` | SQL queries on payload, booster, mission and landing outcome patterns. |
| `05_eda_visualization.ipynb` | Visual exploratory analysis and one-hot encoded features. |
| `06_geospatial_analytics_folium.ipynb` | Interactive geospatial maps of launch sites with success and failure markers. |
| `07_interactive_dashboard_dash_v1.py` | Contour-style Plotly Dash dashboard. |
| `07_interactive_dashboard_dash_v2.py` | Kai-style Plotly Dash dashboard. |
| `08_machine_learning_prediction.ipynb` | Builds, tunes and compares the four classification models. |
| `spacex_launch_dash.csv` | Launch data used by both dashboards. |

---

## Data

| Source | Used for |
| :--- | :--- |
| SpaceX REST API | Launch, booster, payload and launch-site records (with a static JSON fallback). |
| Wikipedia, *List of Falcon 9 and Falcon Heavy launches* (a fixed archived revision) | Supplementary launch records (29 tables scraped). |
| `spacex_launch_dash.csv` | Dashboard data: 56 launches with `Flight Number`, `Launch Site`, `class` (1 = landed, 0 = failed), `Payload Mass (kg)`, `Booster Version` and `Booster Version Category`. |

The notebooks wrangle 90 Falcon 9 launches. The dashboards use the 56-launch CSV above, so the dashboard totals differ from the notebook totals.

---

## Notes and Limitations

- The landing estimator in the dashboards is a nearest-neighbour lookup over the CSV. It is not the tuned model from notebook 08.
- The test set is small (18 launches), so the accuracy differences between models are not statistically meaningful.
- The landing-rate terrain chart is kernel-smoothed from 56 launches, so it is an estimate, not a measurement.
- Dashboard animation is drawn in your browser, so smoothness depends on your graphics hardware.

---

## Tech Stack

- **Languages:** Python, SQL
- **Data:** Pandas, NumPy, SQLite
- **Data collection:** Requests (REST API), BeautifulSoup
- **Visualization:** Matplotlib, Seaborn, Folium, Plotly, Plotly Dash
- **3D in the browser:** three.js (loaded from a CDN)
- **Machine learning:** scikit-learn

---

## Acknowledgements

The notebook structure follows the IBM Skills Network Applied Data Science Capstone labs. Launch data comes from the SpaceX REST API and Wikipedia. The dashboards use [three.js](https://threejs.org/), [Plotly](https://plotly.com/) and [Dash](https://dash.plotly.com/), with fonts from Google Fonts.
