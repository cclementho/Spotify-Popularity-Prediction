import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Page config
st.set_page_config(
    page_title="Spotify Popularity Predictor",
    page_icon="🎵",
    layout="wide"
)

# Load and prep data
@st.cache_data
def load_data():
    df = pd.read_csv("dataset.csv")
    df["is_popular"] = (df["popularity"] >= 50).astype(int)
    return df

@st.cache_resource
def train_models(df):
    """Train all three models and return them with metrics."""
    audio_features = [
        "danceability", "energy", "speechiness", "acousticness",
        "instrumentalness", "liveness", "valence", "loudness", "tempo"
    ]

    X = df[audio_features]
    y = df["is_popular"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Logistic Regression
    log_reg = LogisticRegression(random_state=42, max_iter=1000, class_weight="balanced")
    log_reg.fit(X_train_scaled, y_train)
    log_pred = log_reg.predict(X_test_scaled)

    # Decision Tree
    tree = DecisionTreeClassifier(max_depth=5, random_state=42, class_weight="balanced")
    tree.fit(X_train, y_train)
    tree_pred = tree.predict(X_test)

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42, class_weight="balanced"
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    # Collect metrics
    metrics = {}
    for name, preds in [
        ("Logistic Regression", log_pred),
        ("Decision Tree", tree_pred),
        ("Random Forest", rf_pred),
    ]:
        metrics[name] = {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds),
            "confusion": confusion_matrix(y_test, preds),
        }

    # Feature importance from both interpretable models
    log_coefs = pd.Series(log_reg.coef_[0], index=audio_features).sort_values()
    rf_importances = pd.Series(rf.feature_importances_, index=audio_features).sort_values()

    baseline = 1 - y_test.mean()

    return rf, scaler, metrics, log_coefs, rf_importances, baseline, audio_features


df = load_data()
rf_model, scaler, metrics, log_coefs, rf_importances, baseline, audio_features = train_models(df)

# Sidebar navigation
st.sidebar.title("🎵 Spotify Predictor")
page = st.sidebar.radio("Navigate", ["Explore the Data", "Predict Popularity", "Key Findings"])
st.sidebar.markdown("---")
st.sidebar.markdown(
    "Built by **Clement** · [GitHub](https://github.com/cclementho) · "
    "[Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)"
)


# PAGE 1: EXPLORE THE DATA
if page == "Explore the Data":
    st.title("Explore the Data")
    st.markdown(
        "114,000 Spotify tracks across 114 genres. Pick a genre to see its audio "
        "fingerprint, or use the popularity slider to filter tracks."
    )

    # Genre radar chart
    st.subheader("Genre Audio Fingerprint")

    radar_features = [
        "danceability", "energy", "speechiness", "acousticness",
        "instrumentalness", "liveness", "valence"
    ]

    all_genres = sorted(df["track_genre"].unique())
    default_genres = ["pop", "classical", "hip-hop", "metal"]
    default_idx = [all_genres.index(g) for g in default_genres if g in all_genres]

    selected_genres = st.multiselect(
        "Select genres to compare (up to 6)",
        all_genres,
        default=[all_genres[i] for i in default_idx],
        max_selections=6,
    )

    if selected_genres:
        fig_radar = go.Figure()
        colors = px.colors.qualitative.Set2

        for i, genre in enumerate(selected_genres):
            genre_data = df[df["track_genre"] == genre][radar_features].mean()
            values = genre_data.tolist() + [genre_data.tolist()[0]]
            labels = radar_features + [radar_features[0]]

            fig_radar.add_trace(go.Scatterpolar(
                r=values,
                theta=labels,
                fill="toself",
                name=genre,
                opacity=0.6,
                line=dict(color=colors[i % len(colors)]),
            ))

        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            height=500,
            margin=dict(t=40, b=40),
        )
        st.plotly_chart(fig_radar, use_container_width=True)
    else:
        st.info("Select at least one genre above to see its audio fingerprint.")

    # Popularity slider and track explorer 
    st.subheader("Filter Tracks by Popularity")

    col1, col2 = st.columns([1, 2])
    with col1:
        pop_range = st.slider(
            "Popularity score range",
            min_value=0,
            max_value=100,
            value=(50, 100),
        )
        genre_filter = st.selectbox("Filter by genre (optional)", ["All genres"] + all_genres)

    filtered = df[(df["popularity"] >= pop_range[0]) & (df["popularity"] <= pop_range[1])]
    if genre_filter != "All genres":
        filtered = filtered[filtered["track_genre"] == genre_filter]

    with col2:
        st.metric("Tracks in range", f"{len(filtered):,}")
        st.dataframe(
            filtered[["track_name", "artists", "track_genre", "popularity"] + audio_features]
            .sort_values("popularity", ascending=False)
            .head(50)
            .reset_index(drop=True),
            height=400,
        )

# PAGE 2: PREDICT POPULARITY
elif page == "Predict Popularity":
    st.title("Predict Popularity")
    st.markdown(
        "Adjust the sliders to set audio features, then click **Predict** to see "
        "whether the Random Forest model thinks the track would be popular."
    )

    # Two columns with sliders on left, result on right
    col_sliders, col_result = st.columns([1, 1])

    with col_sliders:
        st.subheader("Set Audio Features")

        danceability = st.slider("Danceability", 0.0, 1.0, 0.60, 0.01,
                                 help="How suitable a track is for dancing (0 = least, 1 = most)")
        energy = st.slider("Energy", 0.0, 1.0, 0.65, 0.01,
                           help="Perceptual measure of intensity and activity")
        speechiness = st.slider("Speechiness", 0.0, 1.0, 0.10, 0.01,
                                help="Presence of spoken words (> 0.66 is probably spoken word)")
        acousticness = st.slider("Acousticness", 0.0, 1.0, 0.20, 0.01,
                                 help="Confidence the track is acoustic")
        instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.01, 0.01,
                                     help="Whether a track contains no vocals")
        liveness = st.slider("Liveness", 0.0, 1.0, 0.15, 0.01,
                             help="Presence of a live audience in the recording")
        valence = st.slider("Valence", 0.0, 1.0, 0.50, 0.01,
                            help="Musical positiveness (0 = sad/angry, 1 = happy/cheerful)")
        loudness = st.slider("Loudness (dB)", -50.0, 5.0, -6.0, 0.1,
                             help="Overall loudness in decibels")
        tempo = st.slider("Tempo (BPM)", 30.0, 250.0, 120.0, 1.0,
                          help="Estimated tempo in beats per minute")

    with col_result:
        st.subheader("Prediction")

        if st.button("🎵 Predict", use_container_width=True):
            input_features = pd.DataFrame([[
                danceability, energy, speechiness, acousticness,
                instrumentalness, liveness, valence, loudness, tempo
            ]], columns=audio_features)

            prediction = rf_model.predict(input_features)[0]
            probability = rf_model.predict_proba(input_features)[0]
            confidence = probability[prediction]

            if prediction == 1:
                st.success(f"**Popular** (confidence: {confidence:.0%})")
            else:
                st.error(f"**Not Popular** (confidence: {confidence:.0%})")

            # Show probability breakdown
            st.markdown("**Probability breakdown:**")
            prob_df = pd.DataFrame({
                "Class": ["Not Popular", "Popular"],
                "Probability": [probability[0], probability[1]],
            })
            fig_prob = px.bar(
                prob_df,
                x="Class",
                y="Probability",
                color="Class",
                color_discrete_map={"Not Popular": "#ff0436", "Popular": "#1DB954"},
                text=prob_df["Probability"].apply(lambda x: f"{x:.1%}"),
            )
            fig_prob.update_layout(
                showlegend=False, height=300, yaxis_range=[0, 1],
                margin=dict(t=20, b=20),
            )
            fig_prob.update_traces(textposition="outside")
            st.plotly_chart(fig_prob, use_container_width=True)

            # Show how the input compares to dataset averages
            st.markdown("**Your input vs. dataset averages:**")
            input_vals = [
                danceability, energy, speechiness, acousticness,
                instrumentalness, liveness, valence
            ]
            avg_vals = df[["danceability", "energy", "speechiness", "acousticness",
                           "instrumentalness", "liveness", "valence"]].mean().tolist()

            compare_fig = go.Figure()
            radar_labels = ["danceability", "energy", "speechiness", "acousticness",
                            "instrumentalness", "liveness", "valence"]

            compare_fig.add_trace(go.Scatterpolar(
                r=input_vals + [input_vals[0]],
                theta=radar_labels + [radar_labels[0]],
                fill="toself", name="Your input",
                line=dict(color="#1DB954"), opacity=0.7,
            ))
            compare_fig.add_trace(go.Scatterpolar(
                r=avg_vals + [avg_vals[0]],
                theta=radar_labels + [radar_labels[0]],
                fill="toself", name="Dataset average",
                line=dict(color="#888"), opacity=0.4,
            ))
            compare_fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                height=400, margin=dict(t=40, b=40),
            )
            st.plotly_chart(compare_fig, use_container_width=True)
        else:
            st.markdown("👈 Adjust the sliders and click **Predict** to see results.")


# PAGE 3: KEY FINDINGS
elif page == "Key Findings":
    st.title("Key Findings")
    st.markdown(
        "Summary of the analysis: which features matter, how the models performed, "
        "and what it all means."
    )

    # Correlation chart 
    st.subheader("How Audio Features Correlate with Popularity")

    correlations = (
        df[audio_features + ["popularity"]]
        .corr()["popularity"]
        .drop("popularity")
        .sort_values()
    )

    fig_corr = px.bar(
        x=correlations.values,
        y=correlations.index,
        orientation="h",
        color=correlations.values,
        color_continuous_scale=["#ff0436", "#888", "#1DB954"],
        labels={"x": "Correlation with Popularity", "y": ""},
    )
    fig_corr.update_layout(
        coloraxis_showscale=False, height=400,
        margin=dict(t=20, b=20),
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown(
        "All correlations are weak individually (none above 0.15). "
        "Loudness is the strongest positive signal, acousticness and "
        "instrumentalness are the strongest negative ones. "
        "No single feature is a good predictor on its own."
    )

    # Model comparison
    st.subheader("Model Comparison")

    model_names = list(metrics.keys())
    metric_types = ["accuracy", "precision", "recall"]

    comparison_data = []
    for name in model_names:
        for m in metric_types:
            comparison_data.append({
                "Model": name,
                "Metric": m.capitalize(),
                "Score": metrics[name][m],
            })

    fig_compare = px.bar(
        pd.DataFrame(comparison_data),
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_map={
            "Accuracy": "#1DB954",
            "Precision": "#F37422",
            "Recall": "#0077C1",
        },
        text=pd.DataFrame(comparison_data)["Score"].apply(lambda x: f"{x:.1%}"),
    )
    fig_compare.update_layout(
        height=400, yaxis_range=[0, 1],
        margin=dict(t=20, b=20),
    )
    fig_compare.update_traces(textposition="outside")
    st.plotly_chart(fig_compare, use_container_width=True)

    col_explain1, col_explain2 = st.columns(2)
    with col_explain1:
        st.markdown(f"""
        **What the metrics mean:**
        - **Accuracy** — % of all predictions that were correct
        - **Precision** — when the model says "popular," how often is it right?
        - **Recall** — of all actually popular songs, how many did the model catch?
        - **Baseline accuracy** (always guessing "not popular"): **{baseline:.1%}**
        """)
    with col_explain2:
        st.markdown("""
        **Key takeaway:**

        Random Forest performed best, catching 68% of popular songs.
        The baseline gets 74% accuracy by never predicting a single popular song,
        which is useless. Our models trade some accuracy to actually find popular tracks.

        All three models hit a similar ceiling, which means we're reaching the limit
        of what audio features alone can tell us.
        """)

    # ── Feature importance ──
    st.subheader("Feature Importance")

    tab1, tab2 = st.tabs(["Random Forest Importance", "Logistic Regression Coefficients"])

    with tab1:
        fig_rf_imp = px.bar(
            x=rf_importances.values,
            y=rf_importances.index,
            orientation="h",
            color_discrete_sequence=["#1DB954"],
            labels={"x": "Feature Importance", "y": ""},
        )
        fig_rf_imp.update_layout(height=400, margin=dict(t=20, b=20))
        st.plotly_chart(fig_rf_imp, use_container_width=True)

    with tab2:
        fig_lr_coef = px.bar(
            x=log_coefs.values,
            y=log_coefs.index,
            orientation="h",
            color=log_coefs.values,
            color_continuous_scale=["#ff0436", "#888", "#1DB954"],
            labels={"x": "Coefficient (positive = more likely popular)", "y": ""},
        )
        fig_lr_coef.update_layout(coloraxis_showscale=False, height=400, margin=dict(t=20, b=20))
        st.plotly_chart(fig_lr_coef, use_container_width=True)

    st.markdown(
        "Both models agree: **loudness**, **danceability**, and **acousticness** "
        "are the most important features. Instrumentalness also ranks high, confirming "
        "that songs without vocals tend to be less popular. Liveness and tempo "
        "don't help much in separating popular from not popular tracks."
    )

    # Conclusions
    st.subheader("Bottom Line")
    st.markdown("""
    Audio features give us a real but limited window into what makes a song popular.
    The models confirm that louder, more danceable, vocal-driven tracks tend to perform
    better. But the strongest drivers of popularity (artist name, marketing, playlist
    placement, social media trends) aren't captured in audio data.

    **What I'd explore next with more time:**
    - Add non-audio features (artist follower count, release date)
    - Try predicting popularity within genres rather than across all tracks
    - Investigate whether the model's mistakes cluster in certain genres
    """)
