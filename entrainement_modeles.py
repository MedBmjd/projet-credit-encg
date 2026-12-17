"""Entraîne, évalue et sauvegarde les deux modèles."""
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from preparation_donnees import DOSSIER, NUM, CAT, charger_donnees, preparateur, separer

NUM_CLF = NUM + ["LoanAmount"]
CAT_CLF = CAT + ["Credit_History"]

def entrainer():
    train, test = separer(charger_donnees())

    # 1) Régression linéaire : montant (on ignore les montants inconnus)
    tr, te = train.dropna(subset=["LoanAmount"]), test.dropna(subset=["LoanAmount"])
    reg = make_pipeline(preparateur(NUM, CAT), LinearRegression())
    reg.fit(tr[NUM + CAT], tr["LoanAmount"])
    p = reg.predict(te[NUM + CAT])
    print(f"Montant  : MAE={mean_absolute_error(te.LoanAmount, p):.1f}  "
          f"RMSE={np.sqrt(mean_squared_error(te.LoanAmount, p)):.1f}  R2={r2_score(te.LoanAmount, p):.2f}")

    # 2) Régression logistique : acceptation (Y=1, N=0)
    clf = make_pipeline(preparateur(NUM_CLF, CAT_CLF), LogisticRegression(max_iter=1000))
    y, yt = (train.Loan_Status == "Y").astype(int), (test.Loan_Status == "Y").astype(int)
    clf.fit(train[NUM_CLF + CAT_CLF], y)
    p = clf.predict(test[NUM_CLF + CAT_CLF])
    proba = clf.predict_proba(test[NUM_CLF + CAT_CLF])[:, 1]
    print(f"Décision : accuracy={accuracy_score(yt, p):.2f}  précision={precision_score(yt, p):.2f}  "
          f"rappel={recall_score(yt, p):.2f}  F1={f1_score(yt, p):.2f}  AUC={roc_auc_score(yt, proba):.2f}")
    print(f"Référence (toujours accepter) : accuracy={yt.mean():.2f}")
    print("Matrice de confusion [[VN FP],[FN VP]] :\n", confusion_matrix(yt, p))

    (DOSSIER / "modeles").mkdir(exist_ok=True)
    joblib.dump(reg, DOSSIER / "modeles/regression_lineaire.joblib")
    joblib.dump(clf, DOSSIER / "modeles/regression_logistique.joblib")
    return reg, clf

if __name__ == "__main__":
    entrainer()
