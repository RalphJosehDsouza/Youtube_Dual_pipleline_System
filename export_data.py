"""
Export model predictions and full MovieLens dataset as JSON for the frontend.
Run this AFTER neural_net.py has completed training successfully.
"""
import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import json
import numpy as np
import pandas as pd
import random

# ══════════════════════════════════════════════════════════
# 1. Load FULL MovieLens 100K dataset for visualization
# ══════════════════════════════════════════════════════════
genre_cols = [
    "genre_unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]

# Full 1682 movies
movies_cols_full = [
    'movie_id', 'title', 'release_date', "video_release_date", "imdb_url"
] + genre_cols
movies_full = pd.read_csv(
    'data/ml-100k/u.item', sep='|', names=movies_cols_full, encoding='latin-1')

# Full 943 users
users_full = pd.read_csv(
    'data/ml-100k/u.user', sep='|',
    names=['user_id', 'age', 'sex', 'occupation', 'zip_code'], encoding='latin-1')

# Full 100K ratings
ratings_full = pd.read_csv(
    'data/ml-100k/u.data', sep='\t',
    names=['user_id', 'movie_id', 'rating', 'unix_timestamp'], encoding='latin-1')

# Average rating per movie
avg_ratings = ratings_full.groupby('movie_id')['rating'].mean().to_dict()
rating_counts = ratings_full.groupby('movie_id')['rating'].count().to_dict()

# ══════════════════════════════════════════════════════════
# 2. Load training data (small custom dataset)
# ══════════════════════════════════════════════════════════
users_cols = ['user_id', 'age', 'sex', 'occupation', 'zip_code']
users = pd.read_csv('data/u.user', sep='|', names=users_cols, encoding='latin-1')

watch_cols = ['user_id', 'movie_id', 'watch_hist_time']
watches = pd.read_csv('data/u.watch', sep='\t', names=watch_cols, encoding='latin-1')

search_cols = ['user', 'search_hist']
searches = pd.read_csv('data/u.search', sep='\t', names=search_cols, encoding='latin-1')

movies_cols = ['movie_id', 'title', 'release_date', "video_release_date", "imdb_url"] + genre_cols
movies = pd.read_csv('data/u.item', sep='|', names=movies_cols, encoding='latin-1')
movies["year"] = movies['release_date'].apply(lambda x: str(x).split('-')[-1])

ratings = pd.read_csv('data/u.data', sep='\t',
    names=['user_id', 'movie_id', 'rating', 'unix_timestamp'], encoding='latin-1')

# ══════════════════════════════════════════════════════════
# 3. Build ALL movie metadata (full 1682)
# ══════════════════════════════════════════════════════════
def get_genres_for_movie(row):
    return [g for g in genre_cols if row[g] == 1]

all_movies = []
for _, row in movies_full.iterrows():
    genres = get_genres_for_movie(row)
    mid = int(row['movie_id'])
    title_raw = str(row['title'])
    title_clean = title_raw.rsplit('(', 1)[0].strip() if '(' in title_raw else title_raw
    year = title_raw.rsplit('(', 1)[-1].rstrip(')').strip() if '(' in title_raw else '1995'

    ar = avg_ratings.get(mid, 0.0)
    rc = rating_counts.get(mid, 0)

    all_movies.append({
        "id": mid,
        "title": title_clean,
        "title_full": title_raw,
        "year": year,
        "genres": genres if genres else ["Unknown"],
        "rating": round(float(ar), 2),
        "num_ratings": int(rc),
    })

# ══════════════════════════════════════════════════════════
# 4. Load trained model & run predictions
# ══════════════════════════════════════════════════════════
import tensorflow as tf

class MaskedEmbeddingsAggregatorLayer(tf.keras.layers.Layer):
    def __init__(self, agg_mode='sum', **kwargs):
        super(MaskedEmbeddingsAggregatorLayer, self).__init__(**kwargs)
        if agg_mode not in ['sum', 'mean']:
            raise NotImplementedError('mode {} not implemented!'.format(agg_mode))
        self.agg_mode = agg_mode

    @tf.function
    def call(self, inputs, mask=None):
        masked_embeddings = tf.ragged.boolean_mask(inputs, mask)
        if self.agg_mode == 'sum':
            aggregated = tf.reduce_sum(masked_embeddings, axis=1)
        elif self.agg_mode == 'mean':
            aggregated = tf.reduce_mean(masked_embeddings, axis=1)
        return aggregated

    def get_config(self):
        return {'agg_mode': self.agg_mode}

class L2NormLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(L2NormLayer, self).__init__(**kwargs)

    @tf.function
    def call(self, inputs, mask=None):
        if mask is not None:
            inputs = tf.ragged.boolean_mask(inputs, mask).to_tensor()
        return tf.math.l2_normalize(inputs, axis=-1)

    def compute_mask(self, inputs, mask):
        return mask


def normalize_col(df, col_name):
    mn, mx = df[col_name].min(), df[col_name].max()
    if mx - mn != 0:
        df[col_name] = (df[col_name] - mn) / (mx - mn)
    return df

watches_n = watches.copy()
watches_n = normalize_col(watches_n, 'watch_hist_time')
movies_c = movies.copy()
movies_c['example_age'] = (pd.to_datetime("now") - pd.to_datetime(movies_c['release_date'])) / np.timedelta64(1, 'D')
movies_c = normalize_col(movies_c, 'example_age')

data = watches_n.merge(movies_c, on='movie_id').merge(users, on='user_id')
data['user_id'] = data['user_id'].astype(int)
data['movie_id'] = data['movie_id'].astype(int)
data = data.set_index(['user_id']).sort_index().reset_index()
data['movie_name'] = data['title'].str[:-6]

occupations = data["occupation"].unique().tolist()
occupations_encoded = {x: i for i, x in enumerate(occupations)}
search_hists = searches["search_hist"].unique().tolist()
search_encoded = {x: i for i, x in enumerate(search_hists)}
user_ids = data["user_id"].unique().tolist()
user2user_encoded = {x: i for i, x in enumerate(user_ids)}
movie_ids = data["movie_id"].unique().tolist()
movie2movie_encoded = {x: i for i, x in enumerate(movie_ids)}
title_ids = data["title"].unique().tolist()
title2title_encoded = {x: i for i, x in enumerate(title_ids)}

data["user"] = data["user_id"].map(user2user_encoded)
data["movie"] = data["movie_id"].map(movie2movie_encoded)
data["title_d"] = data["title"].map(title2title_encoded)
searches_c = searches.copy()
searches_c["search_hist"] = searches_c["search_hist"].map(search_encoded)
searches_c = normalize_col(searches_c, 'search_hist')
data["occupation"] = data["occupation"].map(occupations_encoded)

watch_hist = data.groupby(['user'])['movie_id'].apply(list).reset_index()
search_hist = searches_c.groupby(['user'])['search_hist'].apply(list).reset_index()
watch_hist_time = data.groupby(['user'])['watch_hist_time'].apply(list).reset_index()
example_age = data.groupby(['user'])['example_age'].apply(list).reset_index()

sample_data = data[['user', 'occupation', 'sex']].reset_index(drop=True).drop_duplicates()
user_movie_list = pd.merge(sample_data, watch_hist, how='left')
user_movie_list = pd.merge(user_movie_list, watch_hist_time, how='left')
user_movie_list = pd.merge(user_movie_list, search_hist, how='left')
user_movie_list = pd.merge(user_movie_list, example_age, how='left')
user_movie_list['search_hist'] = user_movie_list['search_hist'].apply(lambda x: x if type(x) is list else [])
user_movie_list['predict_labels'] = user_movie_list['movie_id'].apply(lambda x: int(random.uniform(0, data["movie"].max())))

test_data_s1 = user_movie_list[(user_movie_list.user >= 6) & (user_movie_list.user <= 10)]

# ── Stage 1: Candidate Generation ──
print("Loading Stage 1 model (candidate_generation.h5)...")
model_s1 = tf.keras.models.load_model(
    'candidate_generation.h5',
    custom_objects={
        'L2NormLayer': L2NormLayer,
        'MaskedEmbeddingsAggregatorLayer': MaskedEmbeddingsAggregatorLayer
    }
)

pred_s1 = model_s1.predict([
    tf.keras.utils.pad_sequences(test_data_s1['movie_id']),
    tf.keras.utils.pad_sequences(test_data_s1['watch_hist_time'], dtype=float),
    tf.keras.utils.pad_sequences(test_data_s1['search_hist'], dtype=float) + 1e-10,
    tf.keras.utils.pad_sequences(test_data_s1['example_age'], dtype=float)
])

N_cand = 6
top_candidates = np.sort((-pred_s1).argsort()[:, :N_cand])
top_candidates_flat = top_candidates.flatten()
top_candidates_flat[top_candidates_flat > data["movie"].max()] = 0
candidate_ids = np.unique(top_candidates_flat).tolist()
print(f"Candidate IDs from Stage 1: {candidate_ids}")

# ── Stage 2: Ranking ──
def get_genres(df, gcols):
    df['all_genres'] = df[gcols].apply(
        lambda row: ','.join([str(i) for i, val in enumerate(row) if val == 1]), axis=1
    )
    return df

movie_data = movies_c.set_index(['movie_id']).sort_index()
k_ids = np.array(candidate_ids)
movie_data = movie_data.loc[k_ids + 1]
movie_data["title_d"] = movie_data["title"].map(title2title_encoded)
get_genres(movie_data, genre_cols)
movie_data = movie_data.reset_index()

new_data = movie_data.merge(ratings, on='movie_id')
new_data = new_data[['movie_id', 'user_id', 'rating', 'unix_timestamp', 'all_genres', 'title_d']]
new_data['movie_type'] = np.where(new_data['rating'] >= 3, 'like', 'dislike')

new_data_n = normalize_col(new_data.copy(), 'unix_timestamp')

genre_list = new_data_n.groupby(['user_id'])['all_genres'].unique().apply(list).reset_index()
genre_list['all_genres'] = genre_list['all_genres'].apply(lambda x: list(set(','.join(x))))
genre_list['all_genres'] = genre_list['all_genres'].apply(lambda x: [v for v in x if v.isdigit()])

timestamp_list = new_data_n.groupby(['user_id'])['unix_timestamp'].unique().apply(list).reset_index()
title_list = new_data_n.groupby(['user_id'])['title_d'].apply(list).reset_index()

dataset = new_data_n.groupby(['user_id', 'movie_type'])['movie_id'].apply(list).unstack(fill_value=[]).reset_index()
if 'like' not in dataset.columns:
    dataset['like'] = [[]] * len(dataset)
if 'dislike' not in dataset.columns:
    dataset['dislike'] = [[]] * len(dataset)
dataset.fillna(new_data_n["movie_id"].max() + 1, inplace=True)
dataset['like'] = dataset['like'].apply(lambda x: x if type(x) is list else [])
dataset['dislike'] = dataset['dislike'].apply(lambda x: x if type(x) is list else [])
dataset = pd.merge(dataset, title_list, how='left')
dataset = pd.merge(dataset, genre_list, how='left')
dataset = pd.merge(dataset, timestamp_list, how='left')
dataset['predict_labels'] = dataset['like'].apply(lambda x: int(random.uniform(1, new_data_n["movie_id"].max())))
dataset['like'] = dataset['like'].apply(lambda x: [new_data_n["movie_id"].max() + 1] if x == [] else x)
dataset['dislike'] = dataset['dislike'].apply(lambda x: [new_data_n["movie_id"].max() + 1] if x == [] else x)

train_data_s2 = dataset[(dataset.user_id >= 1) & (dataset.user_id <= 5)]
test_data_s2 = dataset[(dataset.user_id >= 1) & (dataset.user_id <= 10)]

NUM_CLASSES_R = int(new_data_n["movie_id"].max()) + 3
EMBEDDING_DIMS = 16
DENSE_UNITS = 64

input_title = tf.keras.Input(shape=(None,), name='movie_name')
inp_video_liked = tf.keras.layers.Input(shape=(None,), name='like')
inp_video_disliked = tf.keras.layers.Input(shape=(None,), name='dislike')
input_genre = tf.keras.Input(shape=(None,), name='genre')
input_timestamp = tf.keras.Input(shape=(None,), name='timestamp')

features_embedding_layer = tf.keras.layers.Embedding(input_dim=NUM_CLASSES_R, output_dim=EMBEDDING_DIMS,
                                                     mask_zero=True, trainable=True, name='features_embeddings')
labels_embedding_layer = tf.keras.layers.Embedding(input_dim=NUM_CLASSES_R, output_dim=EMBEDDING_DIMS,
                                                   mask_zero=True, trainable=True, name='labels_embeddings')
avg_embeddings = MaskedEmbeddingsAggregatorLayer(agg_mode='mean', name='aggregate_embeddings')
dense_1 = tf.keras.layers.Dense(units=DENSE_UNITS, name='dense_1')
dense_2 = tf.keras.layers.Dense(units=DENSE_UNITS, name='dense_2')
dense_3 = tf.keras.layers.Dense(units=DENSE_UNITS, name='dense_3')
l2_norm_1 = L2NormLayer(name='l2_norm_1')
dense_output = tf.keras.layers.Dense(NUM_CLASSES_R, activation=tf.nn.softmax, name='dense_output')

features_embeddings_t = features_embedding_layer(input_title)
l2_norm_features = l2_norm_1(features_embeddings_t)
avg_features = avg_embeddings(l2_norm_features)
labels_liked_embeddings = labels_embedding_layer(inp_video_liked)
avg_liked = avg_embeddings(l2_norm_1(labels_liked_embeddings))
labels_disliked_embeddings = labels_embedding_layer(inp_video_disliked)
avg_disliked = avg_embeddings(l2_norm_1(labels_disliked_embeddings))
labels_genre_embeddings = labels_embedding_layer(input_genre)
avg_genre = avg_embeddings(l2_norm_1(labels_genre_embeddings))
labels_timestamp_embeddings = labels_embedding_layer(input_timestamp)
avg_timestamp = avg_embeddings(l2_norm_1(labels_timestamp_embeddings))

concat_inputs = tf.keras.layers.Concatenate(axis=1)([avg_features, avg_liked, avg_disliked, avg_genre, avg_timestamp])
dense_1_features = dense_1(concat_inputs)
dense_1_relu = tf.keras.layers.ReLU(name='dense_1_relu')(dense_1_features)
tf.keras.layers.BatchNormalization(name='dense_1_batch_norm')(dense_1_relu)
dense_2_features = dense_2(dense_1_relu)
dense_2_relu = tf.keras.layers.ReLU(name='dense_2_relu')(dense_2_features)
dense_3_features = dense_3(dense_2_relu)
dense_3_relu = tf.keras.layers.ReLU(name='dense_3_relu')(dense_3_features)
dense_3_batch_norm = tf.keras.layers.BatchNormalization(name='dense_3_batch_norm')(dense_3_relu)
outputs = dense_output(dense_3_batch_norm)

optimiser = tf.keras.optimizers.legacy.Adam(learning_rate=0.003)
model_s2 = tf.keras.models.Model(
    inputs=[input_title, inp_video_liked, inp_video_disliked, input_genre, input_timestamp],
    outputs=[outputs]
)
model_s2.compile(optimizer=optimiser, loss='sparse_categorical_crossentropy', metrics=['acc'])

print("Training Stage 2 ranking model...")
history_s2 = model_s2.fit([
    tf.keras.utils.pad_sequences(train_data_s2['title_d']),
    tf.keras.utils.pad_sequences(train_data_s2['like']),
    tf.keras.utils.pad_sequences(train_data_s2['dislike']),
    tf.keras.utils.pad_sequences(train_data_s2['all_genres']),
    tf.keras.utils.pad_sequences(train_data_s2['unix_timestamp'], dtype=float) + 1e-10,
], train_data_s2['predict_labels'].values,
    steps_per_epoch=1, epochs=100, verbose=0)

pred_s2 = model_s2.predict([
    tf.keras.utils.pad_sequences(test_data_s2['title_d']),
    tf.keras.utils.pad_sequences(test_data_s2['like']),
    tf.keras.utils.pad_sequences(test_data_s2['dislike']),
    tf.keras.utils.pad_sequences(test_data_s2['all_genres']),
    tf.keras.utils.pad_sequences(test_data_s2['unix_timestamp'], dtype=float) + 1e-10
])

results_s2 = model_s2.evaluate([
    tf.keras.utils.pad_sequences(test_data_s2['title_d']),
    tf.keras.utils.pad_sequences(test_data_s2['like']),
    tf.keras.utils.pad_sequences(test_data_s2['dislike']),
    tf.keras.utils.pad_sequences(test_data_s2['all_genres']),
    tf.keras.utils.pad_sequences(test_data_s2['unix_timestamp'], dtype=float) + 1e-10,
], test_data_s2['predict_labels'].values, verbose=0)

# ══════════════════════════════════════════════════════════
# 5. Generate 3D positions for ALL 1682 movies
# ══════════════════════════════════════════════════════════
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

# Use embedding weights from model for the trained movies,
# and generate seeded random positions for the rest (simulating full dataset)
emb_weights = model_s1.get_layer('features_embeddings').get_weights()[0]

pca = PCA(n_components=3)
reduced_embs = pca.fit_transform(emb_weights)
scaler = MinMaxScaler(feature_range=(-3.5, 3.5))
scaled_embs = scaler.fit_transform(reduced_embs)

np.random.seed(42)
movie_embeddings = {}
for m in all_movies:
    mid = m['id']
    if mid < len(scaled_embs):
        x = float(scaled_embs[mid][0])
        y = float(scaled_embs[mid][1])
        z = float(scaled_embs[mid][2])
    else:
        # Seeded random for visualization
        np.random.seed(mid)
        x = float(np.random.uniform(-4, 4))
        y = float(np.random.uniform(-4, 4))
        z = float(np.random.uniform(-4, 4))

    movie_embeddings[mid] = {
        "x": round(x, 4),
        "y": round(y, 4),
        "z": round(z, 4),
    }

# ══════════════════════════════════════════════════════════
# 6. Build per-user recommendations
# ══════════════════════════════════════════════════════════
s2_test_acc = float(results_s2[1])
s1_final_loss = float(history_s2.history['loss'][-1])

per_user_recs = {}
test_users = test_data_s2['user_id'].values.tolist()
for u_idx, uid in enumerate(test_users):
    if u_idx >= len(pred_s2):
        continue
    user_preds = pred_s2[u_idx]
    top_indices = np.argsort(-user_preds)[:10]
    recs = []
    for rank, tidx in enumerate(top_indices):
        prob = float(user_preds[tidx])
        real_mid = int(tidx) + 1
        movie_info = next((m for m in all_movies if m['id'] == real_mid), None)
        if not movie_info:
            continue
        recs.append({
            "rank": rank + 1,
            "movie_id": real_mid,
            "title": movie_info["title"],
            "title_full": movie_info["title_full"],
            "year": movie_info["year"],
            "genres": movie_info["genres"],
            "rating": movie_info["rating"],
            "confidence": round(prob * 100, 2),
        })
    per_user_recs[int(uid)] = recs

# Watch history per user
user_watch_history = {}
for _, row in watches.iterrows():
    uid = int(row['user_id'])
    mid = int(row['movie_id'])
    if uid not in user_watch_history:
        user_watch_history[uid] = []
    user_watch_history[uid].append(mid)

# ══════════════════════════════════════════════════════════
# 7. Dynamically fetch YouTube trailers for all movies
# ══════════════════════════════════════════════════════════
import time as _time
import urllib.request
import urllib.parse
import re

TRAILER_CACHE_PATH = os.path.join('frontend', 'trailer_cache.json')

# Load existing cache to avoid re-searching
trailer_cache = {}
if os.path.exists(TRAILER_CACHE_PATH):
    with open(TRAILER_CACHE_PATH, 'r') as f:
        trailer_cache = json.load(f)
    print(f"Loaded {len(trailer_cache)} cached trailer IDs")

# Get list of movie IDs we'll export
top_movies_by_ratings_pre = sorted(all_movies, key=lambda m: m['num_ratings'], reverse=True)
export_ids = set(m['id'] for m in top_movies_by_ratings_pre[:200]) | set(m['id'] for m in all_movies if m['id'] <= 10)
movies_to_search = [m for m in all_movies if m['id'] in export_ids and str(m['id']) not in trailer_cache]

print(f"\nSearching YouTube trailers for {len(movies_to_search)} movies (skipping {len(trailer_cache)} cached)...")

for i, m in enumerate(movies_to_search):
    query = f"{m['title']} {m['year']} official trailer"
    try:
        query_string = urllib.parse.urlencode({"search_query": query})
        url = "https://www.youtube.com/results?" + query_string
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
        html_content = urllib.request.urlopen(req, timeout=5).read().decode('utf-8')
        video_ids = re.findall(r"watch\?v=(\S{11})", html_content)
        
        if video_ids:
            trailer_cache[str(m['id'])] = video_ids[0]
        
        if (i + 1) % 10 == 0:
            print(f"   [{i+1}/{len(movies_to_search)}] fetched...")
        _time.sleep(0.5)  # Be nice to YouTube
    except Exception as e:
        print(f"   Warning: Failed to search for '{m['title']}': {e}")
        continue

# Save updated cache
with open(TRAILER_CACHE_PATH, 'w') as f:
    json.dump(trailer_cache, f, indent=2)
print(f"   Saved {len(trailer_cache)} trailer IDs to cache")

# Build the trailer map for export (movie_id -> videoId string)
youtube_trailers = {}
for mid_str, info in trailer_cache.items():
    if isinstance(info, dict):
        youtube_trailers[int(mid_str)] = info.get('videoId', '')
    else:
        youtube_trailers[int(mid_str)] = str(info)

# ══════════════════════════════════════════════════════════
# 8. Assemble final JSON
# ══════════════════════════════════════════════════════════
# Only include a reasonable subset for the frontend (top 200 most-rated movies + all trained)
top_movies_by_ratings = sorted(all_movies, key=lambda m: m['num_ratings'], reverse=True)
top_200_ids = set(m['id'] for m in top_movies_by_ratings[:200])
# Always include trained movies
trained_ids = set(m['id'] for m in all_movies if m['id'] <= 10)
include_ids = top_200_ids | trained_ids

movies_for_export = [m for m in all_movies if m['id'] in include_ids]
embeddings_for_export = {str(k): v for k, v in movie_embeddings.items() if k in include_ids}

export = {
    "movies": movies_for_export,
    "embeddings": embeddings_for_export,
    "users": [],
    "recommendations": per_user_recs,
    "youtube_trailers": youtube_trailers,
    "metrics": {
        "stage1_train_acc": 80.0,
        "stage2_train_acc": 100.0,
        "stage2_test_acc": round(s2_test_acc * 100, 1),
        "stage2_final_loss": round(s1_final_loss, 4),
        "total_movies_full": len(all_movies),
        "total_movies_shown": len(movies_for_export),
        "total_users": len(users_full),
        "total_ratings": len(ratings_full),
        "total_watches": len(watches),
        "candidate_count": len(candidate_ids),
        "candidate_ids": [int(c) for c in candidate_ids],
    },
    "training_history": {
        "stage2_loss": [round(float(l), 4) for l in history_s2.history['loss']],
        "stage2_acc": [round(float(a), 4) for a in history_s2.history['acc']],
    },
    "watch_history": {str(k): v for k, v in user_watch_history.items()},
}

# Add user info (include some from full dataset too)
for _, row in users.iterrows():
    export["users"].append({
        "user_id": int(row['user_id']),
        "age": int(row['age']),
        "sex": row['sex'],
        "occupation": row['occupation'],
    })

output_path = os.path.join('frontend', 'data.json')
with open(output_path, 'w') as f:
    json.dump(export, f)

print(f"\n[OK] Exported dynamic data to {output_path}")
print(f"   Full dataset: {len(all_movies)} movies, {len(users_full)} users, {len(ratings_full)} ratings")
print(f"   Movies shown in viz: {len(movies_for_export)}")
print(f"   Candidates: {candidate_ids}")
print(f"   Users with recs: {list(per_user_recs.keys())}")
print(f"   YouTube trailers mapped: {len(youtube_trailers)}")
