
import streamlit as st
import pandas as pd
import random
from pathlib import Path
from html import escape

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Netflix Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. NETFLIX DESIGN
# ============================================================

st.markdown("""
<style>
.stApp {
    background: #101010;
    color: white;
}

[data-testid="stSidebar"] {
    background: #171717;
    border-right: 1px solid #333;
}

.hero {
    background: linear-gradient(110deg, #500000, #171717 75%);
    padding: 38px;
    border-radius: 16px;
    border: 1px solid #444;
    margin-bottom: 22px;
}

.hero h1 {
    color: white;
    font-size: 38px;
}

.hero p {
    color: #dddddd;
    font-size: 17px;
}

.metric-card {
    background: #202020;
    padding: 20px 10px;
    border-radius: 12px;
    border: 1px solid #383838;
    text-align: center;
    min-height: 105px;
}

.metric-number {
    color: #E50914;
    font-size: 29px;
    font-weight: 800;
}

.metric-name {
    color: #cccccc;
    font-size: 12px;
}

.detail-card {
    background: #202020;
    padding: 17px;
    border-radius: 10px;
    border-left: 4px solid #E50914;
    margin-bottom: 12px;
    overflow-wrap: anywhere;
}

.detail-label {
    color: #aaaaaa;
    font-size: 12px;
    margin-bottom: 7px;
}

.detail-value {
    color: white;
    font-size: 15px;
    font-weight: 600;
    line-height: 1.6;
}

.sidebar-logo {
    color: #E50914;
    font-size: 30px;
    font-weight: 900;
    letter-spacing: 2px;
}

.sidebar-tagline {
    color: #bbbbbb;
    font-size: 12px;
    line-height: 1.8;
}

.sidebar-heading {
    color: #E50914;
    font-size: 13px;
    font-weight: bold;
    letter-spacing: 1px;
}

.sidebar-footer-number {
    color: #E50914;
    font-size: 25px;
    font-weight: bold;
}

.sidebar-footer-text {
    color: #aaaaaa;
    font-size: 12px;
}

.stButton > button {
    background: #E50914;
    color: white;
    border: none;
    border-radius: 7px;
    font-weight: bold;
}

.stButton > button:hover {
    background: #B20710;
    color: white;
}

.footer {
    text-align: center;
    background: #191919;
    padding: 22px;
    border-radius: 10px;
    color: #aaaaaa;
}

.footer h3 {
    color: #E50914;
}

div[data-testid="stDataFrame"] {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD CLEANED DATA
# ============================================================

@st.cache_data
def load_data():

    path = Path(__file__).parent / "netflix_cleaned.csv"

    if not path.exists():
        raise FileNotFoundError(
            "netflix_cleaned.csv must be in the same folder as app.py"
        )

    data = pd.read_csv(path)

    data.columns = data.columns.str.strip().str.lower()

    expected = [
        "show_id", "type", "title", "director", "cast",
        "country", "date_added", "release_year", "rating",
        "duration", "listed_in", "description"
    ]

    missing = [col for col in expected if col not in data.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data["genre_list"] = data["listed_in"].apply(
        lambda value: [
            x.strip()
            for x in str(value).split(",")
            if x.strip() and x.strip().lower() != "unknown"
        ]
    )

    return data


try:
    df = load_data()
except Exception as error:
    st.error(f"Dataset loading error: {error}")
    st.stop()


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def clean_value(value):

    if pd.isna(value):
        return "Unknown"

    value = str(value).strip()

    if value.lower() in ["", "nan", "none"]:
        return "Unknown"

    return value


def search_column(data, column, query):

    query = str(query).strip().casefold()

    if not query:
        return data

    return data[
        data[column]
        .fillna("")
        .astype(str)
        .str.casefold()
        .str.contains(query, regex=False)
    ]


def split_values(series):

    values = (
        series.fillna("")
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
    )

    return values[
        (values != "") &
        (values.str.casefold() != "unknown")
    ]


# ============================================================
# 5. METRICS
# ============================================================

def show_metrics(data=None):

    data = df if data is None else data

    movies = data["type"].str.casefold().eq("movie").sum()

    shows = data["type"].str.casefold().eq("tv show").sum()

    genres = len({
        genre
        for genre_list in data["genre_list"]
        for genre in genre_list
    })

    countries = len(split_values(data["country"]).unique())

    metrics = [
        (len(data), "TOTAL TITLES"),
        (movies, "MOVIES"),
        (shows, "TV SHOWS"),
        (genres, "GENRES"),
        (countries, "COUNTRIES")
    ]

    cols = st.columns(5)

    for col, (number, label) in zip(cols, metrics):

        with col:

            st.html(f"""
            <div class="metric-card">
                <div class="metric-number">{number:,}</div>
                <div class="metric-name">{label}</div>
            </div>
            """)


# ============================================================
# 6. COMPLETE TITLE DETAILS
# ============================================================

def display_title_details(movie):

    st.html(f"""
    <div class="detail-card">
        <h2 style="color:#E50914;">
            {escape(clean_value(movie['title']))}
        </h2>
        <p>
            {escape(clean_value(movie['type']))}
            |
            {escape(clean_value(movie['release_year']))}
        </p>
    </div>
    """)

    fields = [
        ("Show ID", "show_id"),
        ("Content Type", "type"),
        ("Title", "title"),
        ("Director", "director"),
        ("Cast", "cast"),
        ("Country", "country"),
        ("Date Added", "date_added"),
        ("Release Year", "release_year"),
        ("Rating", "rating"),
        ("Duration", "duration"),
        ("Genre", "listed_in"),
        ("Description", "description")
    ]

    for i in range(0, len(fields), 2):

        cols = st.columns(2)

        for j, col in enumerate(cols):

            if i + j >= len(fields):
                continue

            label, field = fields[i + j]

            with col:

                st.html(f"""
                <div class="detail-card">
                    <div class="detail-label">{label}</div>
                    <div class="detail-value">
                        {escape(clean_value(movie[field]))}
                    </div>
                </div>
                """)


# ============================================================
# 7. NAVIGATION FUNCTION
# ============================================================

def go_to_page(page_name):

    st.session_state["page_nav"] = page_name
    st.session_state["pending_navigation"] = page_name

    st.rerun()


# ============================================================
# 8. RECOMMENDATION ENGINE
# ============================================================

@st.cache_resource
def create_recommendation_model(data):

    content = (
        data["title"].fillna("").astype(str) + " " +
        data["listed_in"].fillna("").astype(str) + " " +
        data["description"].fillna("").astype(str) + " " +
        data["director"].fillna("").astype(str) + " " +
        data["cast"].fillna("").astype(str)
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=10000,
        ngram_range=(1, 2)
    )

    matrix = vectorizer.fit_transform(content)

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_jobs=-1
    )

    model.fit(matrix)

    return matrix, model


try:

    tfidf_matrix, recommendation_model = (
        create_recommendation_model(df)
    )

except Exception as error:

    st.error(f"Recommendation model error: {error}")
    st.stop()


def recommend_titles(show_id, count=5):

    matching = df.index[
        df["show_id"].astype(str) == str(show_id)
    ].tolist()

    if not matching:
        return pd.DataFrame()

    index = matching[0]

    distances, indices = recommendation_model.kneighbors(
        tfidf_matrix[index],
        n_neighbors=min(count + 1, len(df))
    )

    results = []

    for distance, recommended_index in zip(
        distances[0], indices[0]
    ):

        if recommended_index == index:
            continue

        item = df.iloc[recommended_index]

        results.append({
            "Title": item["title"],
            "Type": item["type"],
            "Year": item["release_year"],
            "Genre": item["listed_in"],
            "Rating": item["rating"],
            "Similarity (%)": round((1 - distance) * 100, 2),
            "Show ID": item["show_id"]
        })

        if len(results) >= count:
            break

    return pd.DataFrame(results)


# ============================================================
# 9. SESSION STATE
# ============================================================

if "watchlist" not in st.session_state:
    st.session_state.watchlist = []

if "selected_show_id" not in st.session_state:
    st.session_state.selected_show_id = str(df.iloc[0]["show_id"])

if "recommendation_id" not in st.session_state:
    st.session_state.recommendation_id = str(df.iloc[0]["show_id"])

if "last_recommendations" not in st.session_state:
    st.session_state.last_recommendations = None

if "page_nav" not in st.session_state:
    st.session_state.page_nav = "Home"


# ============================================================
# 10. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.html("""
    <div class="sidebar-logo">NETFLIX</div>
    <div class="sidebar-tagline">
        YOUR ENTERTAINMENT DISCOVERY PLATFORM
    </div>
    """)

    st.divider()

    st.html("""
    <div class="sidebar-heading">DISCOVER</div>
    """)

    menu_items = [
        "🏠  Home",
        "🎬  Explore Movies",
        "🔎  Advanced Search",
        "📖  Movie Details",
        "🤖  Recommendations",
        "📊  Analytics",
        "❤️  My Watchlist"
    ]

    page_mapping = {
        "🏠  Home": "Home",
        "🎬  Explore Movies": "Explore Movies",
        "🔎  Advanced Search": "Advanced Search",
        "📖  Movie Details": "Movie Details",
        "🤖  Recommendations": "Recommendations",
        "📊  Analytics": "Analytics",
        "❤️  My Watchlist": "My Watchlist"
    }

    reverse_mapping = {
        value: key for key, value in page_mapping.items()
    }

    # Synchronize navigation before radio widget creation

    pending_page = st.session_state.pop(
        "pending_navigation", None
    )

    if pending_page in reverse_mapping:

        current_menu = reverse_mapping[pending_page]

        st.session_state["beautiful_sidebar_menu"] = current_menu

    else:

        current_menu = reverse_mapping.get(
            st.session_state.page_nav,
            "🏠  Home"
        )

    selected_menu = st.radio(
        "MAIN MENU",
        menu_items,
        index=menu_items.index(current_menu),
        key="beautiful_sidebar_menu",
        label_visibility="collapsed"
    )

    page = page_mapping[selected_menu]

    st.session_state.page_nav = page

    st.divider()

    st.html("""
    <div class="sidebar-heading">YOUR LIBRARY</div>
    """)

    st.html(f"""
    <div class="sidebar-footer">
        <div class="sidebar-footer-number">{len(df):,}</div>
        <div class="sidebar-footer-text">TOTAL TITLES</div>
        <hr style="border-color:#444;">
        <div style="color:#E50914;font-weight:700;">
            🎬 NETFLIX DISCOVERY
        </div>
        <div class="sidebar-footer-text">
            Powered by Python & Machine Learning
        </div>
    </div>
    """)


# ============================================================
# 11. RESULTS DISPLAY
# ============================================================

def show_results_table(data, key_prefix="results"):

    if data.empty:

        st.warning(
            "No matching titles found. Try changing your filters."
        )

        return

    st.success(f"{len(data):,} matching titles found.")

    visible = data[
        [
            "show_id", "title", "type", "release_year",
            "rating", "duration", "listed_in"
        ]
    ].rename(columns={
        "show_id": "Show ID",
        "title": "Title",
        "type": "Type",
        "release_year": "Release Year",
        "rating": "Rating",
        "duration": "Duration",
        "listed_in": "Genre"
    })

    st.dataframe(
        visible,
        use_container_width=True,
        hide_index=True
    )

    options = data["show_id"].astype(str).tolist()

    labels = {
        str(row["show_id"]):
        f"{row['title']} ({row['type']}, {row['release_year']})"
        for _, row in data.iterrows()
    }

    chosen_id = st.selectbox(
        "Choose a title",
        options,
        format_func=lambda x: labels[x],
        key=f"{key_prefix}_selection"
    )

    if st.button(
        "View Complete Details",
        key=f"{key_prefix}_details"
    ):

        st.session_state.selected_show_id = chosen_id

        # Pass selected ID to details page
        st.session_state["details_page_selection"] = chosen_id

        go_to_page("Movie Details")


# ============================================================
# 12. HOME PAGE
# ============================================================

if page == "Home":

    st.html("""
    <div class="hero">
        <h1>Unlimited Movies. Endless Discoveries.</h1>
        <p>
            Discover movies and television shows.
            Explore entertainment using intelligent search
            and machine learning recommendations.
        </p>
    </div>
    """)

    show_metrics()

    st.divider()

    st.subheader("🎬 Explore Your Entertainment Library")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🎥 Movies")

        st.metric(
            "Movies in Collection",
            f"{df['type'].str.casefold().eq('movie').sum():,}"
        )

        if st.button("Explore Movies", use_container_width=True):
            go_to_page("Explore Movies")

    with col2:

        st.markdown("### 📺 TV Shows")

        st.metric(
            "TV Shows in Collection",
            f"{df['type'].str.casefold().eq('tv show').sum():,}"
        )

        if st.button("Explore TV Shows", use_container_width=True):

            st.session_state["home_type_filter"] = "TV Show"

            go_to_page("Explore Movies")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🔥 Top 10 Genres")

        genres = split_values(
            df["listed_in"]
        ).value_counts().head(10)

        st.bar_chart(genres)

    with col2:

        st.subheader("📅 Latest Release Years")

        yearly = (
            df["release_year"]
            .value_counts()
            .sort_index()
            .tail(15)
        )

        st.line_chart(yearly)

    st.divider()

    st.subheader("✨ Recently Released Titles")

    latest = df.sort_values(
        "release_year",
        ascending=False
    ).head(10)

    st.dataframe(
        latest[
            ["title", "type", "release_year", "rating", "listed_in"]
        ].rename(columns={
            "title": "Title",
            "type": "Type",
            "release_year": "Year",
            "rating": "Rating",
            "listed_in": "Genre"
        }),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 13. EXPLORE MOVIES
# ============================================================

elif page == "Explore Movies":

    st.title("🎬 Explore Collection")

    st.write("Browse and search all movies and TV shows.")

    search = st.text_input(
        "Search by title",
        placeholder="Example: Blood & Water"
    )

    default_type = st.session_state.pop(
        "home_type_filter",
        "All"
    )

    content_type = st.selectbox(
        "Content Type",
        ["All", "Movie", "TV Show"],
        index=["All", "Movie", "TV Show"].index(default_type)
    )

    result = df.copy()

    if content_type != "All":

        result = result[
            result["type"].str.casefold()
            == content_type.casefold()
        ]

    result = search_column(result, "title", search)

    show_results_table(result, "explore")


# ============================================================
# 14. ADVANCED SEARCH
# ============================================================

elif page == "Advanced Search":

    st.title("🔎 Advanced Search")

    st.write("Use multiple filters together to find exact titles.")

    genre_options = sorted(
        split_values(df["listed_in"]).unique().tolist()
    )

    country_options = sorted(
        split_values(df["country"]).unique().tolist()
    )

    rating_options = sorted(
        df.loc[
            df["rating"].fillna("").str.casefold() != "unknown",
            "rating"
        ].dropna().unique().tolist()
    )

    year_min = int(df["release_year"].min())
    year_max = int(df["release_year"].max())

    with st.form("advanced_search_form"):

        st.subheader("Text Search")

        col1, col2 = st.columns(2)

        with col1:

            title_query = st.text_input("🎬 Title")

            director_query = st.text_input("🎥 Director")

        with col2:

            cast_query = st.text_input("👤 Actor / Cast")

            description_query = st.text_input(
                "📝 Description Keyword"
            )

        st.divider()

        st.subheader("Category Filters")

        col1, col2 = st.columns(2)

        with col1:

            type_filter = st.selectbox(
                "Content Type",
                ["All", "Movie", "TV Show"]
            )

            selected_genres = st.multiselect(
                "Genre",
                genre_options,
                placeholder="Select one or more genres"
            )

            selected_countries = st.multiselect(
                "Country",
                country_options,
                placeholder="Select one or more countries"
            )

        with col2:

            selected_ratings = st.multiselect(
                "Rating",
                rating_options,
                placeholder="Select one or more ratings"
            )

            year_range = st.slider(
                "Release Year Range",
                min_value=year_min,
                max_value=year_max,
                value=(year_min, year_max)
            )

            match_mode = st.radio(
                "Match selected genres/countries",
                ["Any selected value", "All selected values"],
                horizontal=True
            )

        submitted = st.form_submit_button(
            "🔍 Search Titles",
            use_container_width=True
        )

    if submitted:

        result = df.copy()

        result = search_column(result, "title", title_query)

        result = search_column(result, "director", director_query)

        result = search_column(result, "cast", cast_query)

        result = search_column(
            result, "description", description_query
        )

        if type_filter != "All":

            result = result[
                result["type"].str.casefold()
                == type_filter.casefold()
            ]

        if selected_genres:

            if match_mode == "Any selected value":

                mask = result["listed_in"].apply(
                    lambda value: any(
                        genre.casefold() in str(value).casefold()
                        for genre in selected_genres
                    )
                )

            else:

                mask = result["listed_in"].apply(
                    lambda value: all(
                        genre.casefold() in str(value).casefold()
                        for genre in selected_genres
                    )
                )

            result = result[mask]

        if selected_countries:

            if match_mode == "Any selected value":

                mask = result["country"].apply(
                    lambda value: any(
                        country.casefold() in str(value).casefold()
                        for country in selected_countries
                    )
                )

            else:

                mask = result["country"].apply(
                    lambda value: all(
                        country.casefold() in str(value).casefold()
                        for country in selected_countries
                    )
                )

            result = result[mask]

        if selected_ratings:

            result = result[
                result["rating"].isin(selected_ratings)
            ]

        result = result[
            result["release_year"].between(
                year_range[0],
                year_range[1]
            )
        ]

        st.session_state["advanced_results"] = result

    if "advanced_results" in st.session_state:

        st.subheader("📋 Search Results")

        show_results_table(
            st.session_state["advanced_results"],
            "advanced"
        )

    else:

        st.info("Select your filters and click Search Titles.")


# ============================================================
# 15. MOVIE DETAILS
# ============================================================

elif page == "Movie Details":

    st.title("📖 Complete Title Details")

    st.write(
        "Search for any title and view all its dataset information."
    )

    detail_search = st.text_input(
        "Search title",
        placeholder="Enter a movie or TV show name..."
    )

    matches = search_column(df, "title", detail_search)

    if matches.empty:

        st.error("No matching title found.")

    else:

        labels = {
            str(row["show_id"]):
            f"{row['title']} | {row['type']} | {row['release_year']}"
            for _, row in matches.iterrows()
        }

        ids = matches["show_id"].astype(str).tolist()

        default_id = str(
            st.session_state.get("selected_show_id", ids[0])
        )

        if default_id not in ids:
            default_id = ids[0]

        # Make sure selection is valid before creating selectbox

        saved_selection = st.session_state.get(
            "details_page_selection"
        )

        if saved_selection not in ids:
            st.session_state["details_page_selection"] = default_id

        selected_id = st.selectbox(
            "Choose a title",
            ids,
            format_func=lambda x: labels[x],
            key="details_page_selection"
        )

        movie = matches[
            matches["show_id"].astype(str) == str(selected_id)
        ].iloc[0]

        st.session_state.selected_show_id = str(selected_id)

        st.divider()

        display_title_details(movie)

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "❤️ Add to Watchlist",
                use_container_width=True
            ):

                if str(selected_id) not in st.session_state.watchlist:

                    st.session_state.watchlist.append(
                        str(selected_id)
                    )

                    st.success("Added to Watchlist!")

                else:

                    st.info(
                        "This title is already in your Watchlist."
                    )

        with col2:

            if st.button(
                "🤖 Find Similar Titles",
                use_container_width=True
            ):

                st.session_state.recommendation_id = str(selected_id)

                go_to_page("Recommendations")


# ============================================================
# 16. RECOMMENDATIONS
# ============================================================

elif page == "Recommendations":

    st.title("🤖 Intelligent Recommendations")

    st.write(
        "TF-IDF and Cosine Similarity based recommendations."
    )

    all_ids = df["show_id"].astype(str).tolist()

    labels = {
        str(row["show_id"]):
        f"{row['title']} ({row['type']})"
        for _, row in df.iterrows()
    }

    default_id = st.session_state.recommendation_id

    if default_id not in all_ids:
        default_id = all_ids[0]

    selected_id = st.selectbox(
        "Select a movie or TV show",
        all_ids,
        index=all_ids.index(default_id),
        format_func=lambda x: labels[x],
        key="recommendation_selection"
    )

    count = st.slider(
        "Number of recommendations",
        1,
        10,
        5
    )

    if st.button(
        "🚀 Generate Recommendations",
        use_container_width=True
    ):

        st.session_state.last_recommendations = recommend_titles(
            selected_id,
            count
        )

    results = st.session_state.last_recommendations

    if results is not None:

        st.subheader("Recommended Titles")

        if results.empty:

            st.warning("No recommendations found.")

        else:

            st.dataframe(
                results.drop(columns=["Show ID"]),
                use_container_width=True,
                hide_index=True
            )

    st.divider()

    st.subheader("🎲 Surprise Me")

    if st.button("Discover a Random Title"):

        random_id = random.choice(all_ids)

        random_movie = df[
            df["show_id"].astype(str) == random_id
        ].iloc[0]

        st.success(
            f"Your random selection: {random_movie['title']}"
        )

        display_title_details(random_movie)


# ============================================================
# 17. ANALYTICS DASHBOARD
# ============================================================

elif page == "Analytics":

    st.title("📊 Netflix Analytics Dashboard")

    st.write(
        "Explore the dataset through visual analytics and insights."
    )

    show_metrics()

    st.divider()

    st.subheader("Dashboard Filters")

    col1, col2 = st.columns(2)

    with col1:

        dashboard_type = st.selectbox(
            "Content Type",
            ["All", "Movie", "TV Show"],
            key="dashboard_type"
        )

    with col2:

        dashboard_years = st.slider(
            "Release Year",
            int(df["release_year"].min()),
            int(df["release_year"].max()),
            (
                int(df["release_year"].min()),
                int(df["release_year"].max())
            ),
            key="dashboard_years"
        )

    dashboard_df = df[
        df["release_year"].between(
            dashboard_years[0],
            dashboard_years[1]
        )
    ].copy()

    if dashboard_type != "All":

        dashboard_df = dashboard_df[
            dashboard_df["type"].str.casefold()
            == dashboard_type.casefold()
        ]

    st.caption(
        f"Dashboard currently showing {len(dashboard_df):,} titles."
    )

    st.divider()

    # Chart 1

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("1. Movies vs TV Shows")

        st.bar_chart(
            dashboard_df["type"].value_counts()
        )

    with col2:

        st.subheader("2. Ratings Distribution")

        rating_counts = (
            dashboard_df[
                dashboard_df["rating"].fillna("")
                .str.casefold() != "unknown"
            ]["rating"]
            .value_counts()
            .head(12)
        )

        st.bar_chart(rating_counts)

    st.divider()

    # Chart 2

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("3. Content Release Trends")

        yearly = (
            dashboard_df.groupby("release_year")
            .size()
            .sort_index()
        )

        st.line_chart(yearly)

    with col2:

        st.subheader("4. Top 10 Genres")

        genre_counts = (
            split_values(dashboard_df["listed_in"])
            .value_counts()
            .head(10)
        )

        st.bar_chart(genre_counts)

    st.divider()

    # Chart 3

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("5. Top 10 Countries")

        country_counts = (
            split_values(dashboard_df["country"])
            .value_counts()
            .head(10)
        )

        st.bar_chart(country_counts)

    with col2:

        st.subheader("6. Top 10 Directors")

        director_counts = (
            split_values(dashboard_df["director"])
            .value_counts()
            .head(10)
        )

        st.bar_chart(director_counts)

    st.divider()

    st.subheader("7. Top 10 Cast Members")

    cast_counts = (
        split_values(dashboard_df["cast"])
        .value_counts()
        .head(10)
    )

    st.bar_chart(cast_counts)

    st.divider()

    st.subheader("📌 Dataset Summary")

    country_values = split_values(dashboard_df["country"])

    director_values = split_values(dashboard_df["director"])

    cast_values = split_values(dashboard_df["cast"])

    summary = pd.DataFrame({

        "Metric": [
            "Titles in Selected Dashboard",
            "Movies",
            "TV Shows",
            "Unique Genres",
            "Unique Countries",
            "Unique Directors",
            "Unique Cast Members",
            "Earliest Release Year",
            "Latest Release Year"
        ],

        "Value": [
            len(dashboard_df),

            dashboard_df["type"].str.casefold().eq("movie").sum(),

            dashboard_df["type"].str.casefold().eq("tv show").sum(),

            len(
                split_values(dashboard_df["listed_in"]).unique()
            ),

            len(country_values.unique()),

            len(director_values.unique()),

            len(cast_values.unique()),

            dashboard_df["release_year"].min(),

            dashboard_df["release_year"].max()
        ]

    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Download Dashboard Data",

        data=dashboard_df.drop(
            columns=["genre_list"],
            errors="ignore"
        ).to_csv(index=False).encode("utf-8"),

        file_name="netflix_dashboard_data.csv",

        mime="text/csv"
    )


# ============================================================
# 18. MY WATCHLIST
# ============================================================

elif page == "My Watchlist":

    st.title("❤️ My Personal Watchlist")

    st.write("Your saved movies and TV shows.")

    if st.session_state.watchlist:

        watchlist_df = df[
            df["show_id"].astype(str).isin(
                st.session_state.watchlist
            )
        ]

        st.success(
            f"{len(watchlist_df)} saved titles."
        )

        for _, movie in watchlist_df.iterrows():

            col1, col2 = st.columns([5, 1])

            with col1:

                st.write(
                    f"🎬 **{movie['title']}** — "
                    f"{movie['type']} | {movie['release_year']}"
                )

            with col2:

                if st.button(
                    "Remove",
                    key=f"remove_{movie['show_id']}"
                ):

                    st.session_state.watchlist.remove(
                        str(movie["show_id"])
                    )

                    st.rerun()

        st.divider()

        st.download_button(
            "📥 Download My Watchlist",

            data=watchlist_df.drop(
                columns=["genre_list"],
                errors="ignore"
            ).to_csv(index=False).encode("utf-8"),

            file_name="netflix_watchlist.csv",

            mime="text/csv"
        )

    else:

        st.info(
            "Your Watchlist is empty. "
            "Open Movie Details and add your favourites."
        )


# ============================================================
# 19. FOOTER
# ============================================================

st.divider()

st.html("""
<div class="footer">
    <h3>🎬 NETFLIX DISCOVERY PLATFORM</h3>
    <p>Explore | Discover | Analyze | Recommend</p>
    <p>Built with Python, Pandas, Scikit-learn and Streamlit</p>
    <p>Movie and TV Show Discovery Application</p>
</div>
""")
