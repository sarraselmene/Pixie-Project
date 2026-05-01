import pandas as pd
import numpy as np

# 1. Chargement des fichiers
df_au = pd.read_csv('labeled_action_units_multi.csv')
df_gaze = pd.read_csv('labeled_gaze_multi.csv')
df_head = pd.read_csv('labeled_head_pose_multi.csv')
df_segments = pd.read_csv('resultats_classifies_segments.csv')

# 2. Création d'un référentiel de frames dynamique pour chaque track_id
# On récupère les track_ids uniques (ex: 1 et 2)
track_ids = df_head['track_id'].unique()
max_frame = int(max(
    df_head['frame_id'].max() if not df_head.empty else 0,
    df_gaze['frame_id'].max() if not df_gaze.empty else 0,
    df_au['frame_id'].max() if not df_au.empty else 0,
    df_segments['end_frame'].max() if not df_segments.empty else 0
))
frames = np.arange(max_frame + 1)  # 0 à max_frame

# Création d'une structure vide (nombre dynamique de lignes par utilisateur)
base_rows = []
for tid in track_ids:
    for f in frames:
        base_rows.append({'frame_id': f, 'track_id': tid})
df_base = pd.DataFrame(base_rows)

# 3. Expansion du fichier segments
# On transforme les intervalles [start_frame, end_frame] en lignes individuelles
expanded_segments = []
for _, row in df_segments.iterrows():
    for f in range(int(row['start_frame']), int(row['end_frame']) + 1):
        segment_data = row.to_dict()
        segment_data['frame_id'] = f
        expanded_segments.append(segment_data)

df_segments_expanded = pd.DataFrame(expanded_segments)
# Supprimer les colonnes de bornes devenues inutiles pour éviter la confusion
df_segments_expanded = df_segments_expanded.drop(columns=['start_frame', 'end_frame'])

# 4. Fusion séquentielle (Left Join sur la base dynamique)
# Cela garantit que vous avez exactement le bon nombre de frames, même si certaines données manquent
print("Fusion en cours...")
final_df = pd.merge(df_base, df_head, on=['frame_id', 'track_id'], how='left')
final_df = pd.merge(final_df, df_gaze, on=['frame_id', 'track_id'], how='left', suffixes=('', '_gaze'))
final_df = pd.merge(final_df, df_au, on=['frame_id', 'track_id'], how='left', suffixes=('', '_au'))
final_df = pd.merge(final_df, df_segments_expanded, on=['frame_id', 'track_id'], how='left')

# 5. Remplissage des valeurs manquantes (Optionnel mais conseillé pour le diagnostic)
# On propage les dernières valeurs connues pour les stats de comportement
final_df = final_df.sort_values(['track_id', 'frame_id'])
final_df = final_df.fillna(method='ffill')

# 6. Sauvegarde
final_df.to_csv('raw_data.csv', index=False)
print(f"Fichier prêt : {max_frame + 1} frames générées par utilisateur.")
