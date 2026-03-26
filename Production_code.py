import pandas as pd
import numpy as np
import pickle

from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

class IDSModelPipeline:
    def __init__(self):
        self.model = None
        self.encoders = {}
        self.service_freq = None
        self.feature_cols = None

    # ========================
    # 🔹 TRAIN FUNCTION
    # ========================
    def fit(self, data):
        data = data.copy()

        # ---- Encode categorical ----
        cat_cols = ['proto', 'state', 'attack_cat']

        for col in cat_cols:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col])
            self.encoders[col] = le

        # ---- Frequency encoding ----
        self.service_freq = data['service'].value_counts()
        data['service'] = data['service'].map(self.service_freq)

        # ---- Feature selection ----
        self.feature_cols = ['dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes',
           'dbytes', 'rate', 'sttl', 'dttl', 'sload', 'dload', 'sloss', 'dloss',
           'sinpkt', 'dinpkt', 'sjit', 'djit', 'swin', 'stcpb', 'dtcpb', 'dwin',
           'tcprtt', 'synack', 'ackdat', 'smean', 'dmean', 'trans_depth',
           'response_body_len', 'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm',
           'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm',
           'is_ftp_login', 'ct_ftp_cmd', 'ct_flw_http_mthd', 'ct_src_ltm',
           'ct_srv_dst', 'is_sm_ips_ports', 'attack_cat']

        X = data[self.feature_cols]
        y = data['label']

        # ---- Model ----
        self.model = XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.01,
            objective='binary:logistic',
            eval_metric='logloss',
            subsample=0.7,
            colsample_bytree=1.0,
            scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
            random_state=42,
            n_jobs=-1
        )

        self.model.fit(X, y)

    # ========================
    # 🔹 PREPROCESS FUNCTION
    # ========================
    def preprocess(self, df):
        df = df.copy()

        # Encode categorical safely
        for col in ['proto', 'state', 'attack_cat']:
            le = self.encoders[col]
            df[col] = df[col].map(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )

        # Service frequency encoding
        df['service'] = df['service'].map(self.service_freq).fillna(0)

        return df[self.feature_cols]

    # ========================
    # 🔹 PREDICT
    # ========================
    def predict(self, df):
        df = self.preprocess(df)
        return self.model.predict(df)

    # ========================
    # 🔹 PREDICT PROBA
    # ========================
    def predict_proba(self, df):
        df = self.preprocess(df)
        return self.model.predict_proba(df)

    # ========================
    # 🔹 SAVE
    # ========================
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    # ========================
    # 🔹 LOAD
    # ========================
    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
# Load dataset
data = pd.read_csv("/content/sample_data/UNSW_NB15_training-set.csv")

# Train
pipeline = IDSModelPipeline()
pipeline.fit(data)

# Save
pipeline.save("ids_pipeline.pkl")