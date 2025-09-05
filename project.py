
import random, math
from datetime import datetime, timedelta
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# optional networkx usage
try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except Exception:
    NETWORKX_AVAILABLE = False

# ---------------------------
# Utilities
# ---------------------------
def generate_synthetic_dataset(n_reviews=1000, n_users=200, n_products=80, fake_rate=0.3, days_back=60):
    random.seed(42)
    np.random.seed(42)
    now = datetime.now()
    fake_templates = [
        "AMAZING product!! Best ever!!! Highly recommend!!!",
        "Worst thing I've ever bought. Waste of money!!!",
        "This is a scam. Do not trust seller!",
        "Best purchase, unbelievable results, buy now!!!",
        "Outstanding!!! five stars!!!"
    ]
    real_templates = [
        "The product arrived on time and performs as described.",
        "Good build quality; works as expected, satisfied with purchase.",
        "Decent for the price. Packaging was fine.",
        "I used this product daily and it seems reliable so far.",
        "Customer service helped me resolve a small issue quickly."
    ]

    rows = []
    for i in range(n_reviews):
        is_fake = random.random() < fake_rate
        text = random.choice(fake_templates if is_fake else real_templates)
        # small random perturbation
        if random.random() < 0.2:
            text += " " + random.choice(["Worth it", "Not good", "Recommend", "Terrible", "Works well"])
        user_id = f"user_{random.randint(1, n_users)}"
        product_id = f"prod_{random.randint(1, n_products)}"
        ts = now - timedelta(days=random.randint(0, days_back),
                             hours=random.randint(0,23),
                             minutes=random.randint(0,59))
        rating = random.choices([1,2,3,4,5], weights=[0.15,0.1,0.2,0.25,0.3])[0]
        helpful_votes = random.randint(0, 30) if not is_fake else random.randint(0, 3)
        not_helpful_votes = random.randint(0, 10)
        seller_responded = int(random.random() < 0.05)
        account_creation = now - timedelta(days=random.randint(1, 1200))
        rows.append({
            "review": text,
            "label": int(is_fake),
            "user_id": user_id,
            "product_id": product_id,
            "timestamp": ts,
            "rating": rating,
            "helpful_votes": helpful_votes,
            "not_helpful_votes": not_helpful_votes,
            "seller_responded": seller_responded,
            "account_creation": account_creation
        })
    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df

# Simple sentiment lexicon fallback (no TextBlob required)
POS_WORDS = {"good","great","best","love","amazing","excellent","awesome","recommend","happy","satisfied","works","reliable"}
NEG_WORDS = {"bad","worst","terrible","awful","scam","fake","disappointed","poor","waste"}

STOPWORDS = set("""
a about above after again against all am an and any are as at be because been
before being below between both but by could did do does doing down during each
few for from further had has have having he her here hers herself him himself
his how i if in into is it its itself me more most my myself no nor not of off
on once only or other our ours ourselves out over own same she should so some
such than that the their theirs them themselves then there these they this those
through to too under until up very was we were what when where which while who
whom why with would you your yours yourself yourselves
""".split())

# simple syllable heuristic for Flesch (approx)
def syllable_count(word):
    word = word.lower()
    vowels = "aeiouy"
    count = 0
    prev_is_v = False
    for ch in word:
        is_v = ch in vowels
        if is_v and not prev_is_v:
            count += 1
        prev_is_v = is_v
    if word.endswith("e") and count>1:
        count -= 1
    return max(1, count)

def flesch_reading_ease(text):
    words = text.split()
    if not words:
        return 0.0
    sentences = max(1, text.count('.') + text.count('!') + text.count('?'))
    syllables = sum(syllable_count(w) for w in words)
    words_count = len(words)
    score = 206.835 - 1.015*(words_count/sentences) - 84.6*(syllables/words_count)
    return score

# ---------------------------
# Feature extraction (per-row)
# ---------------------------
def extract_row_features(row, df):
    text = str(row['review'])
    words = [w.strip(".,!?;:()[]\"'").lower() for w in text.split() if w.strip(".,!?;:()[]\"'")]
    word_count = len(words)
    char_count = len(text)
    sentence_count = max(1, text.count('.') + text.count('!') + text.count('?'))
    avg_word_len = np.mean([len(w) for w in words]) if words else 0.0
    exclamation_count = text.count('!')
    uppercase_ratio = sum(1 for c in text if c.isupper()) / max(1, len(text))
    stopword_ratio = sum(1 for w in words if w in STOPWORDS) / max(1, word_count)
    unique_word_ratio = len(set(words)) / max(1, word_count)
    # word diversity (entropy)
    if word_count:
        counts = Counter(words)
        probs = [c/word_count for c in counts.values()]
        word_entropy = -sum(p*math.log2(p) for p in probs if p>0)
    else:
        word_entropy = 0.0
    flesch = flesch_reading_ease(text)
    # simple sentiment
    pos = sum(1 for w in words if w in POS_WORDS)
    neg = sum(1 for w in words if w in NEG_WORDS)
    sentiment = (pos - neg) / max(1, word_count)
    # POS-like signals using naive suffixes (no tagger)
    adj_count = sum(1 for w in words if w.endswith(('y','ous','ful','ive','able','ible')))
    adv_count = sum(1 for w in words if w.endswith('ly'))
    pronoun_count = sum(1 for w in words if w in {'i','me','my','we','us','our','mine','ours'})
    slang_count = sum(1 for w in words if w in {'lol','omg','btw','lmao','idk','wtf'})

    # metadata & engagement from row
    rating = int(row.get('rating', 3))
    verified = int(row.get('verified', 0)) if 'verified' in row else 0
    helpful_votes = int(row.get('helpful_votes', 0))
    not_helpful_votes = int(row.get('not_helpful_votes', 0))
    seller_responded = int(row.get('seller_responded', 0))
    # helpfulness ratio
    helpfulness_ratio = helpful_votes / (helpful_votes + not_helpful_votes + 1e-9)

    # timestamp features
    timestamp = row.get('timestamp', datetime.now())
    hour = timestamp.hour
    weekday = timestamp.weekday()  # 0=Monday

    # behavioral: account age
    account_creation = row.get('account_creation', timestamp - timedelta(days=365))
    account_age_days = (timestamp - account_creation).days

    # review freq related (will be filled externally): placeholders
    # length deviation (difference from product mean) - compute with df outside
    # reviews_per_day for product (burstiness) - compute with df outside
    # total_reviews_by_user, product_diversity_by_user - compute outside

    base = {
        'word_count': word_count,
        'char_count': char_count,
        'sentence_count': sentence_count,
        'avg_word_len': avg_word_len,
        'exclamation_count': exclamation_count,
        'uppercase_ratio': uppercase_ratio,
        'stopword_ratio': stopword_ratio,
        'unique_word_ratio': unique_word_ratio,
        'word_entropy': word_entropy,
        'flesch_reading_ease': flesch,
        'sentiment_simple': sentiment,
        'adjective_count': adj_count,
        'adverb_count': adv_count,
        'pronoun_count': pronoun_count,
        'slang_count': slang_count,
        'rating': rating,
        'verified': verified,
        'helpful_votes': helpful_votes,
        'not_helpful_votes': not_helpful_votes,
        'helpfulness_ratio': helpfulness_ratio,
        'seller_responded': seller_responded,
        'hour': hour,
        'weekday': weekday,
        'account_age_days': account_age_days
    }
    return base

# ---------------------------
# Main pipeline: dataset -> features -> network -> model
# ---------------------------
def build_features_and_train(df):
    # per-row basic features
    print("Extracting per-row linguistic & metadata features...")
    basic_feats = df.apply(lambda r: extract_row_features(r, df), axis=1, result_type='expand')

    # product-level aggregates for behavioral features
    print("Computing product aggregates for behavioral features (length deviation, burstiness)...")
    df['word_count'] = basic_feats['word_count']
    product_mean_len = df.groupby('product_id')['word_count'].mean().to_dict()
    # reviews per product per day (burstiness)
    df['date'] = df['timestamp'].dt.date
    prod_reviews_per_day = df.groupby(['product_id','date']).size().reset_index(name='counts')
    prod_daily_mean = prod_reviews_per_day.groupby('product_id')['counts'].mean().to_dict()

    # reviewer history features
    total_reviews_by_user = df.groupby('user_id').size().to_dict()
    product_diversity_by_user = df.groupby('user_id')['product_id'].nunique().to_dict()

    # fill advanced behavioral features per row
    print("Filling behavioral features per row...")
    length_dev = []
    reviews_per_day = []
    reviews_by_user_list = []
    product_diversity_list = []

    for idx, row in df.iterrows():
        pid = row['product_id']
        uid = row['user_id']
        wc = row['word_count']
        mean_len = product_mean_len.get(pid, wc)
        length_dev.append(abs(wc - mean_len))
        reviews_per_day.append(prod_daily_mean.get(pid, 0.0))
        reviews_by_user_list.append(total_reviews_by_user.get(uid, 0))
        product_diversity_list.append(product_diversity_by_user.get(uid, 1))

    basic_feats['length_deviation'] = length_dev
    basic_feats['product_reviews_per_day'] = reviews_per_day
    basic_feats['reviews_by_user'] = reviews_by_user_list
    basic_feats['product_diversity_by_user'] = product_diversity_list

    # network/graph features
    print("Building reviewer-product bipartite graph and computing network features...")
    # Use networkx if available; else compute simpler measures
    if NETWORKX_AVAILABLE:
        B = nx.Graph()
        users = df['user_id'].unique().tolist()
        products = df['product_id'].unique().tolist()
        B.add_nodes_from(users, bipartite=0)
        B.add_nodes_from(products, bipartite=1)
        edges = list(zip(df['user_id'], df['product_id']))
        B.add_edges_from(edges)
        # degrees
        user_degree = {u: B.degree(u) for u in users}
        product_degree = {p: B.degree(p) for p in products}
        # connected components
        comp_map = {}
        for i_c, comp in enumerate(nx.connected_components(B)):
            for node in comp:
                comp_map[node] = i_c
        # projected reviewer graph clustering (weighted)
        try:
            reviewer_proj = nx.bipartite.weighted_projected_graph(B, users)
            clustering = nx.clustering(reviewer_proj)
        except Exception:
            clustering = {u: 0.0 for u in users}
    else:
        # simpler pandas fallback
        print("networkx not found — using pandas fallback for network features.")
        user_degree = df.groupby('user_id')['product_id'].nunique().to_dict()
        product_degree = df.groupby('product_id')['user_id'].nunique().to_dict()
        comp_map = {u: 0 for u in df['user_id'].unique()}
        clustering = {u: 0.0 for u in df['user_id'].unique()}

    basic_feats['user_degree'] = df['user_id'].map(lambda u: user_degree.get(u, 0))
    basic_feats['product_degree'] = df['product_id'].map(lambda p: product_degree.get(p, 0))
    basic_feats['component_id'] = df['user_id'].map(lambda u: comp_map.get(u, -1))
    basic_feats['reviewer_clustering'] = df['user_id'].map(lambda u: clustering.get(u, 0.0))

    # reviewer similarity score (Jaccard on product sets) — no embeddings
    print("Computing reviewer similarity (Jaccard over product sets)...")
    user_products = df.groupby('user_id')['product_id'].apply(set).to_dict()
    # for each user compute maximum Jaccard with any other user
    user_max_jaccard = {}
    users = list(user_products.keys())
    for i, u in enumerate(users):
        set_u = user_products[u]
        max_j = 0.0
        # sample other users to reduce O(n^2) cost if many users
        others = users[:i] + users[i+1:]
        for v in others:
            set_v = user_products[v]
            inter = len(set_u & set_v)
            union = len(set_u | set_v)
            j = inter / union if union>0 else 0.0
            if j > max_j:
                max_j = j
        user_max_jaccard[u] = max_j
    basic_feats['user_max_jaccard'] = df['user_id'].map(lambda u: user_max_jaccard.get(u, 0.0))

    # final feature frame
    features_df = basic_feats.fillna(0).reset_index(drop=True)
    return features_df

# ---------------------------
# Run end-to-end
# ---------------------------
print("Generating synthetic dataset...")
df = generate_synthetic_dataset(n_reviews=1200, n_users=300, n_products=150, fake_rate=0.3, days_back=60)
print("Dataset:", df.shape)
print("First few rows:")
print(df.head(3))

# build features
features = build_features_and_train(df)

# Train/test and model
print("Preparing model training...")
X = features
y = df['label'].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
clf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print("\n=== Evaluation ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))

# show top feature importances
importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 15 features by importance:")
print(importances.head(15))

# ---------------------------
# Interactive single review prediction
# ---------------------------
def predict_review_interactive(clf, df, features_df):
    print("\n--- Test a custom review (interactive) ---")
    text = input("Enter review text: ").strip()
    rating = int(input("Enter rating (1-5): ").strip() or 5)
    helpful = int(input("Helpful votes (int, default 0): ").strip() or 0)
    not_helpful = int(input("Not helpful votes (int, default 0): ").strip() or 0)
    seller_resp = int(input("Seller responded? (1/0): ").strip() or 0)
    user_id = input("User id (e.g. user_999): ").strip() or "user_custom"
    product_id = input("Product id (e.g. prod_999): ").strip() or "prod_custom"
    account_days = int(input("Account age in days (int, default 365): ").strip() or 365)

    now = datetime.now()
    row = {
        'review': text,
        'rating': rating,
        'verified': 0,
        'helpful_votes': helpful,
        'not_helpful_votes': not_helpful,
        'seller_responded': seller_resp,
        'user_id': user_id,
        'product_id': product_id,
        'timestamp': now,
        'account_creation': now - timedelta(days=account_days)
    }
    # extract base features for this single row
    base = extract_row_features(row, df)
    # behavioral & network approximations:
    # product mean length and reviews_per_day derived from df
    # (for new product/user, use defaults)
    pid = product_id
    uid = user_id
    product_mean_len = df.groupby('product_id')['review'].apply(lambda s: s.str.split().map(len).mean()).to_dict()
    prod_mean = product_mean_len.get(pid, base['word_count'])
    length_deviation = abs(base['word_count'] - prod_mean)
    prod_reviews_day = df[df['product_id']==pid].groupby(df['timestamp'].dt.date).size().mean() if pid in df['product_id'].values else 0.0
    reviews_by_user = df[df['user_id']==uid].shape[0] if uid in df['user_id'].values else 0
    product_diversity = df[df['user_id']==uid]['product_id'].nunique() if uid in df['user_id'].values else 0
    # network measures approx
    user_degree = df[df['user_id']==uid]['product_id'].nunique() if uid in df['user_id'].values else 0
    product_degree = df[df['product_id']==pid]['user_id'].nunique() if pid in df['product_id'].values else 0
    component_id = -1
    reviewer_clust = 0.0
    # jaccard similarity: compare this (new) user's products with existing users (we have no products), so 0
    user_max_jaccard = 0.0
    # assemble feature vector in same order as training
    row_features = {
        'word_count': base['word_count'],
        'char_count': base['char_count'],
        'sentence_count': base['sentence_count'],
        'avg_word_len': base['avg_word_len'],
        'exclamation_count': base['exclamation_count'],
        'uppercase_ratio': base['uppercase_ratio'],
        'stopword_ratio': base['stopword_ratio'],
        'unique_word_ratio': base['unique_word_ratio'],
        'word_entropy': base['word_entropy'],
        'flesch_reading_ease': base['flesch_reading_ease'],
        'sentiment_simple': base['sentiment_simple'],
        'adjective_count': base['adjective_count'],
        'adverb_count': base['adverb_count'],
        'pronoun_count': base['pronoun_count'],
        'slang_count': base['slang_count'],
        'rating': rating,
        'verified': base.get('verified', 0),
        'helpful_votes': helpful,
        'not_helpful_votes': not_helpful,
        'helpfulness_ratio': helpful / (helpful + not_helpful + 1e-9),
        'seller_responded': seller_resp,
        'length_deviation': length_deviation,
        'product_reviews_per_day': prod_reviews_day,
        'reviews_by_user': reviews_by_user,
        'product_diversity_by_user': product_diversity,
        'user_degree': user_degree,
        'product_degree': product_degree,
        'component_id': component_id,
        'reviewer_clustering': reviewer_clust,
        'user_max_jaccard': user_max_jaccard
    }
    # align with training columns (some names differ: ensure present)
    # training features_df columns:
    train_cols = list(features_df.columns)
    X_row = pd.DataFrame([row_features], columns=train_cols).fillna(0)
    pred = clf.predict(X_row)[0]
    prob = clf.predict_proba(X_row).max() if hasattr(clf, "predict_proba") else None
    print("\nPrediction:", "FAKE Review 🚨" if pred==1 else "GENUINE Review ✅", "prob:", prob)
    print("Feature vector used (excerpt):\n", X_row.T.head(40))
    return pred

# Optionally ask user to test
try:
    ans = input("\nDo you want to test your own review now? (y/n): ").strip().lower()
    if ans == 'y':
        predict_review_interactive(clf, df, features)
except Exception:
    pass

print("\nScript finished.")
