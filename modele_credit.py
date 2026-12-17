"""Utilise les modèles sauvegardés pour analyser un client."""
import joblib
import numpy as np
import pandas as pd
from preparation_donnees import DOSSIER

try:
    reg = joblib.load(DOSSIER / "modeles/regression_lineaire.joblib")
    clf = joblib.load(DOSSIER / "modeles/regression_logistique.joblib")
except Exception:
    # Modèles absents ou incompatibles avec la version de scikit-learn du serveur :
    # on les réentraîne automatiquement (quelques secondes).
    from entrainement_modeles import entrainer
    reg, clf = entrainer()

def analyser(client, montant_demande=0):
    """Retourne le montant estimé, la probabilité d'acceptation et la décision."""
    df = pd.DataFrame([client]).fillna(np.nan)  # champ vide = valeur manquante
    estime = max(float(reg.predict(df)[0]), 0)
    # Si le client précise un montant, c'est celui-là qu'on évalue
    df["LoanAmount"] = montant_demande or estime
    proba = float(clf.predict_proba(df)[0, 1])
    return estime, proba, "ACCEPTÉ" if proba >= 0.5 else "REFUSÉ"
