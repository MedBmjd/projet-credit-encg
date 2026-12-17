"""Chargement, nettoyage et séparation des données."""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DOSSIER = Path(__file__).parent
# Sexe et situation matrimoniale sont exclus : risque de discrimination.
NUM = ["ApplicantIncome", "CoapplicantIncome", "Loan_Amount_Term"]
CAT = ["Dependents", "Education", "Self_Employed", "Property_Area"]

def charger_donnees():
    """Utilise train.csv (Kaggle) s'il est présent, sinon les données simulées."""
    reel = DOSSIER / "train.csv"
    fichier = reel if reel.exists() else DOSSIER / "loan_simule.csv"
    print("Dataset utilisé :", fichier.name)
    return pd.read_csv(fichier)

def preparateur(num, cat):
    """Valeurs manquantes : médiane (numérique), mode (catégoriel).
    Calculé sur l'entraînement seulement, pour éviter la fuite de données."""
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", drop="if_binary")), cat)])

def separer(df):
    """80 % entraînement, 20 % test, même proportion d'acceptations."""
    return train_test_split(df, test_size=0.2, random_state=42, stratify=df["Loan_Status"])
