import os
import pandas as pd
import glob

def sync_persistent_ids(csv_files):
    print("\n[SYNC] Synchronizing persistent_ids across files...")
    dfs = {}
    mapping_data = []
    
    for f in csv_files:
        if os.path.exists(f):
            try:
                df = pd.read_csv(f)
                if not df.empty and "frame_id" in df.columns and "track_id" in df.columns and "persistent_id" in df.columns:
                    dfs[f] = df
                    # Ensure track_id and frame_id are float/int correctly maybe? 
                    # Usually they are ints but sometimes parsed as float, we will keep them as parsed.
                    valid_df = df[(df["persistent_id"].notna()) & (df["persistent_id"] != "unknown") & (df["persistent_id"] != "Unknown")]
                    if not valid_df.empty:
                        mapping_data.append(valid_df[["frame_id", "track_id", "persistent_id"]])
            except Exception as e:
                print(f"[WARN] Could not read {f} for syncing: {e}")
                
    if not mapping_data:
        print("[SYNC] No valid persistent_ids found to synchronize.")
        return
        
    master_df = pd.concat(mapping_data).drop_duplicates(["frame_id", "track_id"])
    
    # We create a dictionary using tuples of (frame_id, track_id)
    master_mapping = master_df.set_index(["frame_id", "track_id"])["persistent_id"].to_dict()
    
    print(f"[SYNC] Found {len(master_mapping)} valid (frame_id, track_id) relationships.")
    
    # Apply mapping
    updates_made = False
    for f, df in dfs.items():
        is_unknown = (df["persistent_id"] == "unknown") | (df["persistent_id"] == "Unknown") | df["persistent_id"].isna()
        original_unknowns = is_unknown.sum()
        
        if original_unknowns > 0:
            unknown_indices = df[is_unknown].index
            
            # Use apply locally to get the values since pandas MultiIndex map can be tricky with types
            def lookup(row):
                return master_mapping.get((row["frame_id"], row["track_id"]), row["persistent_id"])
                
            new_values = df.loc[unknown_indices].apply(lookup, axis=1)
            df.loc[unknown_indices, "persistent_id"] = new_values
            
            new_unknown_count = ((df["persistent_id"] == "unknown") | (df["persistent_id"] == "Unknown") | df["persistent_id"].isna()).sum()
            fixed_count = original_unknowns - new_unknown_count
            
            if fixed_count > 0:
                df.to_csv(f, index=False)
                print(f"  [SYNC] Updated {f}: Fixed {fixed_count} 'unknown' rows.")
                updates_made = True
                
    if not updates_made:
        print("[SYNC] All files are already perfectly synchronized.")

if __name__ == "__main__":
    files = glob.glob("raw*.csv")
    sync_persistent_ids(files)
