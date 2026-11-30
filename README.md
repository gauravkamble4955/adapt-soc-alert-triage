# adapt-soc-alert-triage



ADAPT: Adversarially Robust and Explainable Machine Learning for Security Operations Centre Alert Triage

MSc Cybersecurity Dissertation | University of Hertfordshire, United Kingdom



Research Overview

Security Operations Centres (SOCs) face significant challenges in managing high volumes of security alerts, resulting in false positives, analyst fatigue and potential delays in identifying genuine security incidents.



ADAPT investigates the application of machine learning, adversarial robustness and explainable artificial intelligence (XAI) to improve security alert triage, reduce false positives and support risk-based alert prioritisation within SOC environments.



The research explores how intelligent and transparent decision-support mechanisms can complement human analysts and contribute to more efficient security operations.



Project Description

The project implements and evaluates four machine learning models using the SALAD (SOC Alert Labelled Analysis Dataset):



Random Forest

XGBoost

Logistic Regression

Deep Neural Network (DNN)

The models classify security alerts into three triage categories: Escalate, Investigate and Suppress.



The research incorporates data leakage prevention, feature engineering, class imbalance management, hyperparameter optimisation, adversarial perturbation testing and SHAP-based model explainability.



An interactive Streamlit application provides a practical demonstration of the research, enabling comparative model predictions, alert feature modification, probability visualisation and security alert analysis.



Key Research Findings

Evaluation on 30,000 held-out security alerts identified XGBoost as the best-performing model.



Metric	Result

Accuracy	89.37%

Macro F1-score	88.63%

ROC-AUC	97.72%

False Positive Rate	5.13%

Technologies

Python · scikit-learn · XGBoost · TensorFlow/Keras · SHAP · pandas · NumPy · Streamlit · Jupyter Notebook · Git LFS



Repository Contents

Component	Description

Training.ipynb	Model development and experimental evaluation

Testing.ipynb	Independent model performance evaluation

streamlit\_app.py	Interactive SOC alert triage application

saved\_pipeline/	Trained models and preprocessing artefacts

salad\_\*.csv	Research datasets managed through Git LFS

Academic Status

This project was developed as part of an MSc Cybersecurity dissertation at the University of Hertfordshire. It represents original academic research that has not been formally published in a journal or conference.



The implementation is a research prototype intended for academic, educational and professional portfolio purposes. It has not been validated for production SOC environments.



Dataset usage and redistribution are subject to the original provider's licensing terms.



Author

Gaurav Kamble



MSc Cybersecurity | University of Hertfordshire, United Kingdom 

