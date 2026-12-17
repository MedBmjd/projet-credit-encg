"""Application bancaire. Lancer : streamlit run application_credit.py"""
import streamlit as st
from modele_credit import analyser

st.title("🏦 Simulateur de crédit par IA")
oui_non = {"No": "Non", "Yes": "Oui"}
with st.form("client"):
    client = {
        "ApplicantIncome": st.number_input("Revenu mensuel du demandeur", 0, value=5000),
        "CoapplicantIncome": st.number_input("Revenu mensuel du co-demandeur", 0, value=0),
        "Loan_Amount_Term": st.selectbox("Durée (mois)", [360, 240, 180, 120]),
        "Dependents": st.selectbox("Personnes à charge", ["0", "1", "2", "3+"]),
        "Education": st.selectbox("Études", ["Graduate", "Not Graduate"],
                                  format_func={"Graduate": "Diplômé", "Not Graduate": "Non diplômé"}.get),
        "Self_Employed": st.selectbox("Travailleur indépendant", list(oui_non), format_func=oui_non.get),
        "Property_Area": st.selectbox("Zone du bien", ["Urban", "Semiurban", "Rural"]),
        "Credit_History": st.selectbox("Historique de crédit favorable", [1.0, 0.0],
                                       format_func={1.0: "Oui", 0.0: "Non"}.get),
    }
    demande = st.number_input("Montant demandé, en milliers (0 = montant estimé)", 0, value=0)
    envoyer = st.form_submit_button("Analyser la demande")

if envoyer:
    estime, proba, decision = analyser(client, demande)
    st.metric("Montant estimé (en milliers)", f"{estime:.0f}")
    st.metric("Probabilité d'acceptation", f"{proba:.0%}")
    st.progress(proba)
    (st.success if decision == "ACCEPTÉ" else st.error)(f"Décision simulée : {decision}")
    st.caption("Simulation pédagogique, sans valeur d'engagement bancaire.")
