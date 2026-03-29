# Predicting Spotify Track Popularity From Audio Features

**[Try the Live App](https://spotify-popularity-predictionn.streamlit.app/)**

Can a song's audio profile tell us if it'll be popular? I built classification models to predict whether a Spotify track would be "popular" (popularity score >= 50) using audio features like danceability, energy, loudness, and acousticness. The project includes a full analysis notebook and a deployed Streamlit web app where you can input any song's audio features and get a popularity prediction.

## What I Found

Audio features contain a real but limited signal about popularity. Random Forest performed best, catching 68% of popular songs. Loudness, danceability, and acousticness were the most important predictors across all models.

The key takeaway: **what makes a song popular has more to do with the artist, playlist placement, and marketing than how the music actually sounds.** All three models hit a similar ceiling, suggesting we're reaching the limit of what audio features alone can tell us.

## Live Demo

The Streamlit app lets you:
- **Explore the data** — compare audio fingerprints across 114 genres with interactive radar charts
- **Predict popularity** — adjust audio feature sliders and get a real-time prediction from the Random Forest model
- **See key findings** — interactive versions of the correlation charts, model comparisons, and feature importance analysis

## Questions Explored

1. What audio features are associated with popular songs?
2. Do different genres have different audio patterns?
3. What are the characteristics of high-popularity tracks?

## Approach

1. Explored the dataset and visualized how audio features relate to popularity
2. Created a binary target: popular (>= 50) vs not popular
3. Trained and compared three models: Logistic Regression, Decision Tree, and Random Forest
4. Evaluated using accuracy, precision, recall, and confusion matrices
5. Analyzed feature importance to identify what drives predictions
6. Deployed as an interactive web app with Streamlit

## Dataset

[Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) — 114,000 tracks across 114 genres

## Tools Used

Python, pandas, matplotlib, seaborn, scikit-learn, Plotly, Streamlit
