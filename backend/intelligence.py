"""Semantic retrieval and a completion-only Random Forest. Never ranks people."""
import hashlib
import logging
import os
import re
from functools import lru_cache
import numpy as np
from sklearn.ensemble import RandomForestClassifier

log = logging.getLogger(__name__)
MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
CATEGORIES = ['Electronics', 'Books', 'Clothes', 'Furniture']
_model = None
search_mode = 'keyword fallback (demo)'

def initialize_embeddings():
    global _model, search_mode
    if os.getenv('EMBEDDING_MODE', 'local') == 'fallback':
        return
    try:
        import torch
        torch.set_num_threads(1)
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME, local_files_only=os.getenv('EMBEDDING_MODE', 'local') != 'download')
        search_mode = 'all-MiniLM-L6-v2 · cosine similarity'
    except Exception as exc:
        log.warning('MiniLM unavailable; using explicit demo keyword fallback: %s', exc)

@lru_cache(maxsize=1024)
def embed(text):
    if _model is not None:
        return _model.encode(text, normalize_embeddings=True).tolist()
    words = re.findall(r'[a-z0-9]+', text.lower())
    aliases = {'computers':'laptop','computer':'laptop','laptops':'laptop','clothing':'clothes','shirts':'clothes','textbooks':'book','books':'book','chairs':'chair','desks':'desk'}
    v = np.zeros(384)
    for word in words:
        word = aliases.get(word, word)
        v[int(hashlib.sha256(word.encode()).hexdigest(),16) % 384] += 1
    return (v / max(np.linalg.norm(v), 1)).tolist()

def similarity(a,b):
    return float(np.dot(a,b) / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-9))

def distance_km(a,b):
    from math import radians, sin, cos, asin, sqrt
    lat1,lat2 = radians(a['lat']),radians(b['lat'])
    dlat,dlon = lat2-lat1,radians(b['lon']-a['lon'])
    return round(6371*2*asin(sqrt(sin(dlat/2)**2+cos(lat1)*cos(lat2)*sin(dlon/2)**2)),1)

FEATURE_NAMES = ['distance_km','category_index','quantity','transport_arranged','pickup_window_hours','hours_until_pickup','both_confirmed','previous_completed_bookings','travel_minutes','traffic_delay_ratio']

class CompletionPredictor:
    """Seeded synthetic history demonstrates predict_proba, not validated accuracy."""
    def __init__(self):
        rng = np.random.default_rng(42)
        n = 1600
        X = np.column_stack([rng.uniform(1,60,n),rng.integers(0,4,n),rng.integers(1,25,n),rng.integers(0,2,n),rng.uniform(.5,8,n),rng.uniform(1,168,n),rng.integers(0,2,n),rng.integers(0,25,n)])
        travel=X[:,0]*rng.uniform(1.1,1.6,n)/rng.uniform(18,45,n)*60
        delay=rng.uniform(0,1.5,n)
        X=np.column_stack([X,travel*(1+delay),delay])
        logits = 1.1-X[:,0]*.035+X[:,3]*.9+X[:,4]*.12+X[:,6]*.8+np.minimum(X[:,7],10)*.05-X[:,2]*.015-np.maximum(0,X[:,8]-X[:,4]*60)*.025-X[:,9]*.45
        y = rng.binomial(1,1/(1+np.exp(-logits)))
        self.model = RandomForestClassifier(n_estimators=120,max_depth=7,min_samples_leaf=12,random_state=42,n_jobs=1).fit(X,y)
    def predict(self, features):
        features=list(features)
        if len(features)==8:features += [features[0]/25*60,0]  # independent planning assumption, not traffic data
        if len(features)!=len(FEATURE_NAMES):raise ValueError('Unexpected prediction feature schema')
        return round(float(self.model.predict_proba([features])[0,1]),3)

predictor = CompletionPredictor()
