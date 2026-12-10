# AIDA 2152 Research Log

## Music Recommendation System with LLM Integration

## 1. Project purpose and assignment mapping

The goal of this project was to build a complete music recommendation workflow using a Spotify track dataset. The workflow had to cover data preparation, two different recommendation approaches, LLM integration, recommendation explanations, and conversational music discovery.

The implementation follows the assignment in this order:

1. Clean the Spotify track dataset and create reproducible synthetic user feedback.
2. Build collaborative-filtering and content-based recommenders.
3. Configure and test one LLM API.
4. Use the LLM to explain one recommendation from each recommender.
5. Convert a natural-language music request into measurable preferences and return matching tracks.
6. Document the workflow in the README and present the results in the PowerPoint deck.

The notebooks are designed to be run in sequence because the first notebook creates the CSV files used by the later notebooks.

## 2. Project structure and execution order

### `1_data_processing.ipynb`

This notebook prepares the source data and generates simulated feedback.

### `2_recommendation_systems.ipynb`

This notebook loads the processed files and implements both recommendation methods.

### `3_llm_setup.ipynb`

This notebook configures the DeepSeek API through the OpenAI-compatible Python client and tests the connection.

### `4_llm_explanations.ipynb`

This notebook generates one collaborative-filtering explanation and one content-based explanation.

### `5_conversational_discovery.ipynb`

This notebook interprets a natural-language request, validates the resulting feature ranges, and returns ranked tracks.

### `README.txt` and `requirements.txt`

The README explains setup, file dependencies, generated files, LLM behavior, and submission contents. The requirements file lists the Python packages needed to run the notebooks.

## 3. Step 1 — Data processing

### 3.1 Loading the Spotify dataset

The first notebook searches for `spotify_tracks.csv` in either the `datasets/` directory or the project directory. This makes the notebook easier to run from different working directories while still producing outputs in the project-level `data/` directory.

The source dataset contained 114,000 rows. Before cleaning, the notebook checked missing values and found one incomplete value in each of the `artists`, `album_name`, and `track_name` fields.

### 3.2 Cleaning strategy

The notebook applied the following operations:

1. Rows without a `track_id` were removed.
2. Duplicate track IDs were removed so that one track ID mapped to one stable row.
3. Audio-feature columns were converted to numeric values with coercion for invalid entries.
4. Rows containing any remaining missing value were removed.
5. The index was reset after each filtering stage.
6. Assertions verified that at least 40,000 tracks remained and that no missing cells were left.

The cleaning results were:

- Initial rows: 114,000
- Duplicate rows removed: 24,259
- Rows removed because of missing values after deduplication: 1
- Final cleaned tracks: 89,740
- Remaining missing cells: 0

The cleaned table retains the audio features needed later, including `danceability`, `energy`, `valence`, `tempo`, and `acousticness`. These features represent measurable properties of the audio rather than user behavior.

### 3.3 Simulating users and ratings

The source dataset contains tracks but no users, listening histories, or ratings. To satisfy the collaborative-filtering requirement, the notebook created 50 simulated users named `user_000` through `user_049`.

The random generator uses seed `2152`, which makes the experiment reproducible. For each user:

1. A random number between 20 and 100 tracks was selected.
2. Tracks were sampled without replacement, so a user did not rate the same track twice.
3. Each selected track received a random integer rating from 1 to 5.
4. Each rating was stored as one row in the interaction table.

The resulting long-format interaction table contains three required fields:

- `user_id`: the simulated user who gave the rating;
- `track_index`: the row position of the track in the cleaned track table;
- `rating`: an integer from 1 to 5.

The final interaction count was 2,855 ratings.

### 3.4 Building the user-track matrix

The interaction table was reshaped with a pivot operation. Rows represent users, columns represent track row indices, and cell values represent ratings. Missing user-track pairs were filled with zero, where zero means that the user has not rated that track.

The resulting matrix had:

- 50 user rows;
- 2,810 track columns that appeared in at least one interaction;
- 97.97% sparsity, meaning that 97.97% of cells were zero.

This high sparsity is expected because each user rated only a very small subset of the 89,740-track catalog. It also explains why content-based similarity is useful as a complementary method.

### 3.5 Saved outputs

The notebook saves the following files in `data/`:

- `processed_tracks.csv`: the cleaned track table;
- `user_track_interactions.csv`: the long-format simulated ratings;
- `user_track_matrix.csv`: the wide user-track rating matrix, including user IDs in its index.

## 4. Step 2 — Recommendation systems

The second notebook loads the three generated CSV files. It converts the matrix column names back to integers because they represent row positions used with `DataFrame.iloc`.

The five audio features used for content similarity are:

- danceability;
- energy;
- valence;
- tempo;
- acousticness.

Before calculating content similarity, the feature matrix is standardized with `StandardScaler`. This is important because tempo is measured on a much larger numerical scale than the features that range from 0 to 1.

### 4.1 Collaborative filtering

The function `get_collaborative_recommendations(user_id, n=5)` recommends tracks from user behavior.

The procedure is:

1. Select the target user's row from the user-track matrix.
2. Calculate cosine similarity between the target user and every user.
3. Set the target user's self-similarity to zero.
4. Keep up to the ten most similar users with positive similarity.
5. Calculate a similarity-weighted rating for every candidate track.
6. Ignore tracks already rated by the target user.
7. Sort the remaining tracks by predicted score and return the top `n` tracks.

If no positive-similarity neighbors are available, the implementation uses the average matrix rating as a fallback. This prevents the function from failing on an unusual or extremely sparse user profile.

The example used `user_000`. One collaborative result was **“Amar é Tudo (Ao Vivo)” by Djavan**, with a recommendation score of 5.0. The score is produced from the rating patterns of similar users rather than from direct audio-feature matching.

### 4.2 Content-based filtering

The function `get_content_recommendations(track_id, n=5, exclude_track_indices=None)` recommends tracks that sound similar to a seed track.

The procedure is:

1. Find the seed track by its Spotify `track_id`.
2. Compare the seed feature vector with all standardized feature vectors using cosine similarity.
3. Exclude the seed track and any explicitly supplied track indices.
4. Skip duplicate track-name and artist pairs.
5. Return the highest-scoring remaining tracks.

The implementation compares one seed row with the full feature matrix instead of calculating an all-pairs 40,000-by-40,000 matrix. This keeps memory use practical for a laptop.

The example returned **“How Soon Is Now? - 2011 Remaster” by The Smiths**, with a similarity of 0.999983. The similarity score reflects audio-feature proximity, not shared user ratings.

For explanation and user-history use, the content-based function can receive the user's rated track indices as exclusions. This prevents exact history items from being returned, although a related version such as a remaster may still appear because it has a different track index.

## 5. Step 3 — LLM setup

The project uses the DeepSeek chat API through the OpenAI-compatible Python client.

The configuration is:

- Base URL: `https://api.deepseek.com`
- Model: `deepseek-chat`
- Environment variable: `DEEPSEEK_API_KEY`

The key is loaded from `.env` and is never printed or placed in a notebook cell. The client is created with the API key and base URL, and the setup notebook sends a small test request asking the model to return an exact confirmation sentence.

The recorded test response was:

`AIDA 2152 connection successful.`

The project also includes non-API fallbacks. The explanation notebook can produce a fact-based explanation if the API is unavailable, and the conversational notebook can use rule-based preference parsing if the API is unavailable or returns invalid JSON.

## 6. Step 4 — LLM recommendation explanations

### 6.1 Verified facts before prompting

Python computes recommendation facts before calling the LLM. This keeps the language model from inventing track values or changing the meaning of a numeric feature.

For `danceability`, `energy`, and `valence`, the notebook assigns these labels:

- 0.00–0.33: low;
- 0.34–0.66: medium;
- 0.67–1.00: high.

Tempo is passed as BPM and is not described with the low/medium/high labels.

### 6.2 Prompt template

The shared prompt contains:

- the same user's top-rated listening history;
- the recommended track and artist;
- the recommendation method;
- verified danceability, energy, valence, and tempo values;
- explicit instructions to preserve the supplied labels;
- a requirement to produce exactly two concise sentences.

This design separates computation from narration: Python provides the evidence, while the LLM turns the evidence into readable language.

### 6.3 Collaborative explanation example

For `user_000`, the top-rated history included:

**“How Soon Is Now?” by The Smiths; “Song Of My Father” by Urban Rescue; and “Public Enemy No. 1” by Intence;Govana.**

The collaborative recommender returned **“Amar é Tudo (Ao Vivo)” by Djavan**. Python verified the following features:

- danceability: 0.34, medium;
- energy: 0.27, low;
- valence: 0.23, low;
- tempo: 181.1 BPM.

The generated explanation correctly focused on similar-user rating patterns and repeated the verified feature descriptions without changing their labels.

### 6.4 Content-based explanation example

The content recommender used the user's highest-rated track as a seed and excluded the user's exact history indices. It returned **“How Soon Is Now? - 2011 Remaster” by The Smiths**.

Python verified:

- danceability: 0.40, medium;
- energy: 0.93, high;
- valence: 0.72, high;
- tempo: 190.8 BPM.

The explanation correctly described the result as a content-based match and identified it as a different track ID representing a related remastered version. This example also shows an important limitation: track-ID exclusion does not automatically treat alternate versions as the same musical work.

## 7. Step 5 — Conversational discovery

The fifth notebook allows a user to describe a desired listening situation in ordinary language.

### 7.1 Preference understanding

The example request was:

**“I want something energetic for my workout.”**

The LLM is asked to return only JSON with five numeric fields:

- `energy_min`;
- `danceability_min`;
- `valence_min`;
- `tempo_min`;
- `tempo_max`.

The code validates every value, clips feature thresholds to valid ranges, clips tempo to 0–250 BPM, and swaps the tempo bounds if they are reversed.

The validated preferences for the example were:

- energy at least 0.75;
- danceability at least 0.60;
- valence at least 0.50;
- tempo from 120 to 180 BPM.

### 7.2 Filtering and progressive relaxation

The system first tries to satisfy all four constraints. If too few tracks are found, it relaxes the conditions in stages:

1. all preferences;
2. relaxed tempo;
3. relaxed tempo and valence;
4. energy and danceability only;
5. closest matches after all exact filters fail.

For the example request, all preferences produced enough candidates, so no relaxation was required. The final results were ranked by a preference-distance score, where a score closer to 1 indicates a closer match.

The five displayed tracks included:

1. **“Da sprach der alte Häuptling der Indianer” — Willi Herren**;
2. **“Licht am Fahrrad” — Mike Der Bademeister; Schwalmrebellen**;
3. **“Dik Work (feat. DJ Funk)” — dj funk; TJR**;
4. **“Blau wie das Meer - Bierkönig Version” — Tobee**;
5. **“Ra Ta Ta 2011” — Mallorca Cowboys**.

All five matched the exact filter in the displayed example and received a match score of 1.0.

## 8. Reliability and reproducibility choices

Several implementation decisions were made to make the project easier to reproduce and inspect:

- A fixed random seed, `2152`, controls synthetic ratings.
- The data-processing notebook uses assertions for minimum dataset size and zero remaining missing cells.
- Track row indices are stored explicitly in interactions so later notebooks can look up rows with `.iloc`.
- Audio features are standardized before content similarity.
- The content method avoids a large all-pairs similarity matrix.
- Recommendation functions exclude items already rated by the target user when the relevant history is available.
- LLM prompts use verified facts and explicit feature-label ranges.
- Conversational preferences are validated before filtering.
- API failure fallbacks keep the notebooks usable for demonstration and testing.

## 9. Limitations and future improvements

The user ratings are simulated rather than collected from real listening behavior. Therefore, the collaborative recommendations demonstrate the required method but should not be interpreted as evidence of real user preferences.

The matrix is highly sparse, and random ratings can cause several collaborative recommendations to receive the same score. A larger set of realistic interactions would make the behavioral signal more meaningful.

Content similarity uses only five audio features. Adding genre, artist, release year, lyrics, or learned embeddings could improve semantic relevance. The current duplicate handling is based on exact track-name and artist pairs, so remasters and alternate versions may still appear.

Finally, an LLM can produce fluent text without guaranteeing correctness. The project reduces this risk by calculating facts in Python, constraining the prompt, validating JSON preferences, and providing deterministic fallbacks. A production system would also need offline evaluation metrics, user feedback, safety checks, and monitoring of API cost and latency.

## 10. Final outcome

The final workflow demonstrates how a traditional recommender can be extended with an LLM without giving the LLM control over the underlying numerical facts. Data processing creates a reproducible foundation, collaborative and content-based methods provide complementary recommendation signals, and the LLM makes the results easier to understand and explore through explanations and natural-language discovery.
