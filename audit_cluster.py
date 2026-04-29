import numpy as np
import joblib
import pandas as pd
from tensorflow.keras.models import load_model

# 1. Chargement des données et modèles
X_all = np.load('processed/final_features.npy')
encoder = load_model('pixie_encoder.keras')
kmeans = joblib.load('artifacts/pixie_kmeans_model.pkl')
feature_names = joblib.load('artifacts/pixie_feature_names.pkl')

# 2. Reshape pour le BiLSTM
n_seq = X_all.shape[0] // 50
X_seq = X_all[:n_seq*50].reshape(n_seq, 50, 48)

# 3. Prédiction
latent_vectors = encoder.predict(X_seq)
clusters = kmeans.predict(latent_vectors)

# 4. Préparation du DataFrame
labels = np.repeat(clusters, 50) 
df_full = pd.DataFrame(X_all[:n_seq*50], columns=feature_names)
df_full['cluster'] = labels

# 5. Mapping granulaire basé sur vos nouvelles définitions
def get_detailed_label(row):
    # Cluster 3: Engagé (Hand raising, écoute)
    if row['cluster'] == 3:
        return "Engaged / Active (Hand Raising)"
    # Cluster 1: Social / Restless (Postural shifting, talking)
    elif row['cluster'] == 1:
        return "Social / Restless (Postural shifting)"
    # Cluster 2: Fatigué (Yawing, Slouching)
    elif row['cluster'] == 2:
        return "Fatigued / Disengaged (Slouching/Yawing)"
    # Cluster 0: Distrait
    else:
        return "Distracted / Daydreaming"

df_full['detailed_label'] = df_full.apply(get_detailed_label, axis=1)

# 6. Affichage du profil détaillé
print("\n--- ANALYSE COMPORTEMENTALE DÉTAILLÉE ---")
detailed_summary = df_full.groupby('detailed_label').mean().round(3)
print(detailed_summary)

# Sauvegarde
detailed_summary.to_csv('audit_comportemental_final.csv')
