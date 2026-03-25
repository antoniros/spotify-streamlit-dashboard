# https://www.kaggle.com/datasets/abdulszz/spotify-most-streamed-songs
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, pearsonr
import numpy as np
import seaborn as sns
import sqlite3

DB_PATH = "artists.db"

# ----------------------------STREAMLIT CONFIG---------------------------------------
st.set_page_config(
    page_title="Spotify data analysis",
    layout="wide"
)
st.title("Spotify analysis: What streams the best?")
st.caption(
    "Looking for correlations between musical characteristics and streaming perofrmance!"
)
uploaded = st.file_uploader("Upload your CSV file")
show_raw = st.checkbox("Show raw data")
st.warning("Attention! If the box is unticked the uploaded dataset will "
           "automatically be preprocessed and cleaned before analysis. Be careful some functions may not work, or "
           "even worse, produce untrue results for unprocessed data!!")


# ----------------------DATABASE CONFIG-----------------------------------
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    return conn


def create_table_artists():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "CREATE TABLE IF NOT EXISTS artists ("
        "artist_name TEXT PRIMARY KEY,"
        "number_of_songs INTEGER,"
        "top_song TEXT,"
        "max_streams INTEGER,"
        "mean_streams REAL,"
        "best_platform TEXT"
        ")"
    )
    conn.commit()
    conn.close()


def add_artist(artist):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO artists ("
        "artist_name, number_of_songs, top_song, max_streams, mean_streams, best_platform) VALUES (?, ?, ?, ?, ?, ?)",
        (artist[0], int(artist[1]), artist[2], int(artist[3]), float(artist[4]), artist[5])
    )
    conn.commit()
    conn.close()


def get_artist(artist_name):
    conn = get_connection()
    cur = conn.cursor()
    if artist_name != "all artists":
        cur.execute(
            "SELECT * FROM artists WHERE artist_name = ?",
            (artist_name,)
        )
        rows = cur.fetchone()
    else:
        cur.execute(
            "SELECT * FROM artists"
        )
        rows = cur.fetchall()
    conn.close()
    return rows


# --------------------STREAMLIT FUNCTIONS---------------------------------
def preprocess_data(data_df):
    temp_df = data_df.copy()
    temp_df.columns = temp_df.columns.str.strip().str.replace("%", "pct")

    # Get rid of useless columns
    temp_df = temp_df[['track_name', 'artist(s)_name', 'in_spotify_playlists',
                       'in_spotify_charts', 'streams', 'in_apple_playlists', 'in_apple_charts',
                       'in_deezer_playlists', 'in_deezer_charts', 'in_shazam_charts', 'bpm', 'key',
                       'mode', 'danceability_pct', 'valence_pct', 'energy_pct', 'acousticness_pct',
                       'instrumentalness_pct', 'liveness_pct', 'speechiness_pct']]

    # Ensuring right numeric columns
    for col in ['in_spotify_playlists', 'in_spotify_charts', 'streams', 'in_apple_playlists', 'in_apple_charts',
                'in_deezer_playlists', 'in_deezer_charts', 'in_shazam_charts', 'bpm', 'danceability_pct', 'valence_pct', 'energy_pct', 'acousticness_pct',
                'instrumentalness_pct', 'liveness_pct', 'speechiness_pct']:
        temp_df[col] = temp_df[col].astype('str').str.replace(',', '')
        temp_df[col] = pd.to_numeric(temp_df[col], errors="coerce")

    # Delete all rows with NaN in streams as we need streams to get results (in this case 1 row)
    temp_df = temp_df.dropna(subset="streams")
    temp_df = temp_df.reset_index(drop=True)

    return temp_df


def return_aggregated_data(df):
    sorted_df = df.sort_values(by="streams", ascending=False)
    spotify_playlist_sum = df["in_spotify_playlists"].sum()
    apple_playlist_sum = df["in_apple_playlists"].sum()
    deezer_playlist_sum = df["in_deezer_playlists"].sum()

    artists_data = sorted_df.groupby("artist(s)_name").agg(
        number_of_songs=("track_name", "count"),
        top_song=("track_name", "first"),
        max_streams=("streams", "max"),
        mean_streams=("streams", "mean"),
        total_spotify_pls=("in_spotify_playlists", "sum"),
        total_apple_pls=("in_apple_playlists", "sum"),
        total_deezer_pls=("in_deezer_playlists", "sum")
    ).reset_index()

    artists_data["spotify"] = artists_data["total_spotify_pls"] / spotify_playlist_sum
    artists_data["apple"] = artists_data["total_apple_pls"] / apple_playlist_sum
    artists_data["deezer"] = artists_data["total_deezer_pls"] / deezer_playlist_sum

    artists_data["best_platform"] = artists_data[["spotify", "apple", "deezer"]].idxmax(axis=1)

    artists_data = artists_data[
        ["artist(s)_name", "number_of_songs", "top_song", "max_streams", "mean_streams", "best_platform"]]
    return artists_data


def panel_overview(df, n_head):
    st.subheader("Overview")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 1️⃣ Shape & Basic Info")
        st.write("Number of rows:", df.shape[0])
        st.write("Number of columns:", df.shape[1])

        st.write("**First few rows**")
        st.dataframe(df.head(n_head))

    with col2:
        st.markdown("#### 2️⃣ Column Names")
        st.write(list(df.columns))

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("#### 3️⃣ Numeric Summary (describe)")
        num_df = df.select_dtypes(include="number")
        if not num_df.empty:
            st.dataframe(num_df.describe())
        else:
            st.info("No numeric columns found.")

    with col4:
        st.markdown("#### 4️⃣ Categorical Summary (describe)")
        cat_df = df.select_dtypes(exclude="number")
        if not cat_df.empty:
            st.dataframe(cat_df.describe(include="all"))
        else:
            st.info("No categorical/non-numeric columns found.")

    col5, col6 = st.columns(2)

    with col5:
        st.markdown("#### 5️⃣ Missing Values Count and %")
        missing_count = df.isna().sum().to_frame("missing_count")
        missing_pct = (df.isna().mean() * 100).to_frame("missing_%")
        missing_df = pd.concat([missing_count, missing_pct], axis=1)
        st.dataframe(missing_df)

    with col6:
        st.markdown("#### 6️⃣ Data Types and Unique Values")
        dtypes_df = df.dtypes.to_frame("dtype")
        unique_counts = df.nunique().to_frame("n_unique")
        types_df = pd.concat([dtypes_df, unique_counts], axis=1)
        st.dataframe(types_df)


def panel_continuous(df, column, bins):
    st.write(f"### Histogram and density plot of: {column}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 1️⃣ Histogram")
        data = df[column].dropna()
        if data.empty:
            st.write("No non-missing values in this column.")
            return

        plot, ax = plt.subplots()
        ax.hist(data, bins=bins)
        ax.set_xlabel(column)
        ax.set_ylabel("Count")
        st.pyplot(plot)

    with col2:
        st.markdown("#### 2️⃣ Density plot")
        data = df[column].dropna()
        if data.empty:
            st.write("No non-missing values in this column.")
            return

        plot, ax = plt.subplots()
        sns.kdeplot(data)
        ax.set_xlabel(column)
        ax.set_ylabel("Density")
        st.pyplot(plot)


def panel_categorical(data_df, column, how_many):
    st.write(f"### Barplot and pie chart of: {column}")
    col1, col2 = st.columns(2)
    vc = data_df[column].value_counts().head(how_many)

    with col1:
        st.markdown("#### 1️⃣ Barplot")
        plot, ax = plt.subplots()
        ax.bar(vc.index.astype(str), vc.values)
        ax.set_xticklabels(vc.index.astype(str), rotation=45, ha="right")
        ax.set_xlabel(column)
        ax.set_ylabel("Count")
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(plot)

    with col2:
        st.markdown("#### 2️⃣ Pie chart")
        ee = np.zeros(how_many)
        ee[0] = 0.2
        plot, ax = plt.subplots()
        ax.pie(vc.values, labels=vc.index.astype(str), explode=ee, autopct='%1.1f%%')
        ax.set_title(f"Distribution of {column}")
        st.pyplot(plot)


def panel_correlation(df, col):
    st.write(f"### Correlation of {col} with the number of streams")
    if col == "streams":
        st.info("Nothing interesting here, the correlation is 1 :)")
        return
    col1, col2 = st.columns(2)
    data = df[[col, "streams"]].dropna()
    if data.empty:
        st.write("No non-missing values in this column, can't calculate correlation.")
        return

    with col1:
        st.markdown("#### 1️⃣ Correlation")
        cor, p = np.round(pearsonr(data[col], data["streams"]), 3)
        if p >= 0.05:
            result = f"The result is not statistically significant. p-value = {p}."
        elif p >= 0.001:
            result = f"The result is statistically significant. p-value = {p}."
        else:
            result = f"The result is statistically significant. p-value < 0.001."
        st.markdown(f"Correlation between {col} and streams is {cor}. " + result)

    with col2:
        st.markdown("#### 2️⃣ Scatter Plot")
        plot, ax = plt.subplots()
        ax.scatter(data[col], data["streams"])
        ax.set_xlabel(col)
        ax.set_ylabel("Streams")
        st.pyplot(plot)


def panel_key(df):
    st.write(f"### Boxplot and violin distribution of streams within key gruops")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 1️⃣ Boxplot")
        plot, ax = plt.subplots()
        sns.boxplot(data=df, x="key", y="streams", ax=ax, palette="pastel")
        ax.set_title("Distribution of Streams by Key")
        ax.set_xlabel("Key")
        ax.set_ylabel("Streams")
        st.pyplot(plot)

    with col2:
        st.markdown("#### 2️⃣ Violin Plot")
        plot, ax = plt.subplots()
        sns.violinplot(data=df, x="key", y="streams", ax=ax, palette="pastel")
        ax.set_title("Distribution of Streams by Key")
        ax.set_xlabel("Key")
        ax.set_ylabel("Streams")
        st.pyplot(plot)


def panel_songs_and_artists(df, for_streams, artist_saver):
    st.subheader("Songs by popularity and artist data saver")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"#### 1️⃣ Songs by {for_streams} sorted by popularity")
        if for_streams == "all artists":
            st.dataframe(df[["artist(s)_name", "track_name", "streams"]].sort_values(by="streams", ascending=False))
        else:
            display_df = df.loc[df["artist(s)_name"] == for_streams, ["track_name", "streams"]]
            st.dataframe(display_df.sort_values(by="streams", ascending=False))

    with (col2):
        st.markdown("#### 2️⃣ Artist data saver")
        artists_data = return_aggregated_data(df)

        if artist_saver != "all artists":
            this_artists_data = artists_data[artists_data["artist(s)_name"] == artist_saver].iloc[0]

        data_from_db = get_artist(artist_saver)

        if not data_from_db:
            if artist_saver == "all artists":
                st.warning(f"Currently no data in the database!")
            else:
                st.warning(f"{artist_saver} not in database!")
                if st.button("Add artist data to the database"):
                    add_artist(this_artists_data)
                    st.info(f"{artist_saver} added!")
        else:
            if artist_saver == "all artists":
                st.markdown(f"Data about all artists found in the database:")
                display_data = pd.DataFrame(
                    data_from_db,
                    columns=["artist_name", "number_of_songs", "top_song", "max_streams", "mean_streams",
                             "best_platform"]
                )
                st.dataframe(display_data)
            else:
                st.markdown(f"Data about {artist_saver} found in the database:")
                display_data = pd.DataFrame(
                    [data_from_db],
                    columns=["artist_name", "number_of_songs", "top_song", "max_streams", "mean_streams",
                             "best_platform"]
                )
                st.dataframe(display_data)


# -------------------------MAIN APP------------------------------------
if uploaded:

    create_table_artists()
    raw_df = pd.read_csv(uploaded)
    processed_df = preprocess_data(raw_df)
    df = raw_df if show_raw else processed_df

    st.sidebar.header("Customization")

    st.sidebar.markdown("# Overview controls")
    max_rows = len(df)
    review_rows = min(10, max_rows) if max_rows > 0 else 5
    n_head = st.sidebar.slider(
        "Rows in preview (head)",
        min_value=1,
        max_value=max(1, max_rows),
        value=max(1, review_rows),
    )

    st.sidebar.markdown("# Continuous controls")
    bins = st.sidebar.slider(
        "Number of bins (continuous histograms)",
        min_value=5,
        max_value=50,
        value=20,
    )

    numerical_columns = df.select_dtypes(include="number").columns.tolist()
    cont_column = st.sidebar.selectbox(
        "Column for histogram and density plot",
        options=numerical_columns,
        index=0,
    )

    st.sidebar.markdown("# Categorical controls")
    cat_columns = df.select_dtypes(exclude="number").columns.tolist()
    cat_column = st.sidebar.selectbox(
        "Column for histogram and piechart",
        options=cat_columns,
        index=0,
    )

    if df[cat_column].nunique() >= 5:
        value_temp = 5
    else:
        value_temp = df[cat_column].nunique()
    if df[cat_column].nunique() > 30:
        max_value_temp = 30
    else:
        max_value_temp = df[cat_column].nunique()
    min_value_temp = 3
    if min_value_temp >= max_value_temp:
        top_n = df[cat_column].nunique()
        st.sidebar.markdown(f"Only {top_n} values for {cat_column}")
    else:
        top_n = st.sidebar.slider(
            "Top N categories (categorical bar plots and piechart)",
            min_value=min_value_temp,
            max_value=max_value_temp,
            value=value_temp,
        )

    st.sidebar.markdown("# Correlation controls")
    corr_column = st.sidebar.selectbox(
        "Column for streams correlation calculation",
        options=numerical_columns,
        index=0,
    )

    artists = sorted(df["artist(s)_name"].unique().tolist())
    artists_and_all = ["all artists"] + artists
    st.sidebar.markdown("# Song popularity controls")
    top_column = st.sidebar.selectbox(
        "Selects artist(s) to check popularity for!",
        options=artists_and_all,
        index=0,
    )

    st.sidebar.markdown("# Artist data sever controls")
    art_column = st.sidebar.selectbox(
        "Select artist to look for in the database!",
        options=artists_and_all,
        index=0,
    )

    tab_overview, tab_continuous, tab_categorical, tab_correlation, tab_key, tab_songs_and_artists = st.tabs(
        ["Overview", "Continuous", "Categorical", "Correlation",
         "Performance of songs by key", "Browse songs and artists"]
    )

    with tab_overview:
        st.subheader("Aim of study")
        st.markdown("The aim of this study is to explore the relationship between various musical "
                    "characteristics and song popularity, as well as compare song performance on "
                    "different streaming platforms.")
        panel_overview(df, n_head)

    with tab_continuous:
        panel_continuous(df, cont_column, bins)

    with tab_categorical:
        panel_categorical(df, cat_column, top_n)

    with tab_correlation:
        panel_correlation(df, corr_column)

    with tab_key:
        panel_key(df)

    with tab_songs_and_artists:
        panel_songs_and_artists(df, top_column, art_column)

else:
    st.info("Upload a CSV file to explore it in the tabs.")
