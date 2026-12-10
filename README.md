# Music Recommendation Lab

An end-to-end music recommendation project built with Python, pandas, NumPy, and Streamlit. It combines collaborative filtering, content-based similarity, conversational preference parsing, and grounded LLM explanations.

## Demo preview

![Streamlit demo](screenshots/app-demo.png)

## Demo

Run the showcase page locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app supports three flows:

- conversational discovery from a natural-language request;
- content-based recommendations from a selected seed track;
- collaborative recommendations for one of the reproducible simulated users.

LLM features are optional. Without `DEEPSEEK_API_KEY`, the app uses deterministic rule-based parsing and fact-based explanations.

## Dataset

The full dataset is not included in this repository. Download the [Spotify Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) and place the CSV at:

```text
datasets/spotify_tracks.csv
```

The dataset was published by MaharshiPandya on Kaggle. Please review the dataset page's current license and attribution requirements before redistributing the data.

On first run, the project cleans the source data and creates local intermediate files under `data/`. These CSV files are intentionally ignored by Git.

## Project structure

```text
app.py                         Streamlit showcase
src/recommender.py             Reusable data and recommendation logic
1_*.ipynb ... 5_*.ipynb        Original research workflow notebooks
research_log.md                Research and design notes
requirements.txt               Python dependencies
```

## Notes

The original dataset contains tracks and audio features but no user histories or ratings. The collaborative-filtering component therefore uses reproducible synthetic ratings for 50 demo users; these are not real listening histories.

The project retains the numbered notebooks as a transparent research record. The Streamlit page imports the reusable Python module so the main demo does not depend on notebook execution order.
