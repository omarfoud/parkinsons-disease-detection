import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.metrics import accuracy_score

# Load the dataset
df = pd.read_csv('parkinsons.data')

# Print the first 5 rows of the dataset
#print(df.head())
#print(df.isnull().sum())
#print(df.info())

# Split the dataset into features and target variable
X = df.drop(['status','name'], axis=1)
y = df['status']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train the Support Vector Machine model
model = svm.SVC(kernel='linear')
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate the accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print('Accuracy:', accuracy)

import pickle
filename = 'parkinsons_model.sav'
pickle.dump(model, open(filename, 'wb'))
loaded_model = pickle.load(open(filename, 'rb'))

new_data = np.array([[119.992, 157.302, 74.997, 0.00784, 0.00007, 0.0037, 
                      0.00554, 0.01109, 0.0462, 0.426, 0.022, 0.031, 0.0437, 
                      0.088, 0.0047, 0.0108, 0.0146, 0.030, 0.010, 0.015, 
                      0.017, 0.037]])

# Preprocess the input
new_data = scaler.transform(new_data)

# Predict
prediction = loaded_model.predict(new_data)

print("\nPrediction:")
print(prediction)
print("-" * 50)
print("Parkinson's Disease" if prediction[0] == 1 else "Healthy")

