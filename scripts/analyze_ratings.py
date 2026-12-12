import argparse
import pandas as pd
import numpy as np
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratings", type=str, default="outputs/review_pack/doctor_rating_sheet.csv")
    parser.add_argument("--key", type=str, default="outputs/review_pack/answer_key.csv")
    args = parser.parse_args()

    ratings_path = Path(args.ratings)
    key_path = Path(args.key)
    
    if not ratings_path.exists():
        print(f"File not found: {ratings_path}. Clinicians must fill this out first.")
        return
        
    df_ratings = pd.read_csv(ratings_path)
    df_key = pd.read_csv(key_path)
    
    merged = pd.merge(df_ratings, df_key, on="Case ID")
    
    n_cases = len(merged)
    print(f"Total cases analyzed: {n_cases}")
    
    # Check if filled
    # Just basic reporting logic expecting integer or empty values
    has_agreements = df_ratings["Agree with Model? (Y/N)"].notna()
    filled_count = has_agreements.sum()
    print(f"Cases with 'Agree with Model' filled out: {filled_count}")
    
    print("\nNOTE: The sample is deliberately enriched with errors. Agreement rate is NOT an accuracy estimate.")
    if filled_count > 0:
        agree_mask = merged["Agree with Model? (Y/N)"].str.upper().str.startswith("Y").fillna(False)
        print(f"Agreement with Model's Prediction: {agree_mask.sum()} / {filled_count} ({agree_mask.mean():.1%})")
        
    has_clinician_grade = df_ratings["Clinician Grade (0-4)"].notna()
    c_grades = df_ratings[has_clinician_grade]
    if len(c_grades) > 0:
        c_grades_vals = pd.to_numeric(c_grades["Clinician Grade (0-4)"], errors='coerce')
        valid_c_grades = c_grades_vals.notna()
        if valid_c_grades.sum() > 0:
            c_grades_vals = c_grades_vals[valid_c_grades]
            true_grades = merged.loc[c_grades_vals.index, "True Grade"]
            accuracy_vs_dataset = (c_grades_vals == true_grades).mean()
            print(f"Clinician agreement with underlying dataset labels: {accuracy_vs_dataset:.1%}")
            
    heatmap_scores = pd.to_numeric(df_ratings["Heatmap Sensible (1-5)"], errors='coerce')
    if heatmap_scores.notna().sum() > 0:
        print(f"Mean Heatmap Sensibility (1-5): {heatmap_scores.mean():.2f}")
        
    usefulness = pd.to_numeric(df_ratings["Usefulness (1-5)"], errors='coerce')
    if usefulness.notna().sum() > 0:
        print(f"Mean Usefulness (1-5): {usefulness.mean():.2f}")
        
    # Since we don't have multiple raters dynamically handled here yet (just one sheet),
    # Cohen's kappa between reviewer and model can be calculated
    if len(c_grades) > 0 and valid_c_grades.sum() > 0:
        from sklearn.metrics import cohen_kappa_score
        c_grades_vals = c_grades_vals.astype(int)
        model_grades = merged.loc[c_grades_vals.index, "Model Predicted Grade_y"].astype(int)
        k = cohen_kappa_score(c_grades_vals, model_grades, labels=[0,1,2,3,4])
        print(f"Cohen's Kappa (Clinician vs Model): {k:.3f}")
        
if __name__ == "__main__":
    main()
