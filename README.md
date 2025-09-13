# 🧠 Parkinson's Disease Detection with SVM

This project applies **Support Vector Machine (SVM)** with a linear kernel to detect whether a person has Parkinson's disease based on biomedical voice measurements.  

---

## 📂 Project Structure

├── disease_detetion.py # Main script (preprocessing, training, evaluation, prediction)
├── parkinsons.data # Dataset (voice measurements for Parkinson's patients and healthy individuals)
├── parkinsons_model.sav # Saved trained model (generated after running the script)
├── requirements.txt # Dependencies
└── README.md # Project documentation

---

## ⚙️ Requirements

Install dependencies using:

```bash

pip install -r requirements.txt

🚀 How to Run

Clone the repository:

git clone https://github.com/omarfoud/parkinsons-disease-detection.git

cd parkinsons-disease-detection

Run the script:

python disease_detetion.py


Outputs:

Console prints:

Accuracy score on test set

Example prediction for a new patient data point

Message: "Parkinson's Disease" or "Healthy"

Saves a trained model:

parkinsons_model.sav

🔬 Approach

Dataset: parkinsons.data (UCI ML Parkinson's Dataset)

Features:

Biomedical voice measurements (frequency, jitter, shimmer, etc.)

Target:

status (1 → Parkinson’s, 0 → Healthy)

Steps:

Split into training and test sets (80/20)

Standardize features with StandardScaler

Train an SVM (linear kernel) classifier

Evaluate with accuracy score

Save trained model with pickle

Prediction:

Accepts new data, preprocesses it, and predicts if patient is healthy or has Parkinson’s

📊 Example Output

Accuracy: 0.87

Prediction:
[1]
--------------------------------------------------
Parkinson's Disease


(Accuracy may vary depending on random split.)

📌 Dataset

The dataset (parkinsons.data) contains 24 voice measurement features per patient, along with:

name: Patient ID

status: Disease status (1 → Parkinson’s, 0 → Healthy)

🤝 Contribution

Contributions are welcome! Open an issue or submit a pull request to improve the project.