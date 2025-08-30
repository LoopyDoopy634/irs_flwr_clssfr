#This script trains a simple Logistic Regression model to classify the Iris Flower through 4 attributes-
# 1. Sepal Length
# 2. Sepal Width
# 3. Petal Length
# 4. Petal Width

import pandas as pd   #pandas is used for reading the csv file into a dataframe for our code.
from sklearn.model_selection import train_test_split   #train_test_split makes it easier to split the dataset into training and testing sets.
from sklearn.linear_model import LogisticRegression   #LogisticRegression contains our ML model that we'll use.
from sklearn.metrics import accuracy_score   #accuracy_score is used to compare the prediction to the test data and see how much the accuracy of our trained model is.
import joblib   #joblib is used to save and load the model.
import os   #os is used for creating directories and paths.

dataset_folder = 'datasets'   #Name of the folder we have the dataset saved in.
dataset_name = 'IRIS.csv'   #Name of the dataset file.
file_path = os.path.join(dataset_folder, dataset_name)   #Join the folder and file name to get the full path of the file.
df = pd.read_csv(file_path)   #Read the csv file and store the dataset into a dataframe variable.

print("Dataset loaded successfully.")
print("\nFirst 5 rows of the dataset:")
print(df.head())   #Prints the first 5 rows fo the dataset.

X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]   #These are the attributes that will be used to train the model.
y = df['species']   #This column has the predicted values.

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)   #Split the data into 70-30 training and test data.

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")

model = LogisticRegression(max_iter=200)    #Creating an instace of a Logistic Regression model with a maximum of 200 iterations.
model.fit(X_train, y_train)   #Train the model over the training data.

print("\nModel training complete.")

y_pred = model.predict(X_test)   #Use the model and the test data to predict the test values.
accuracy = accuracy_score(y_test, y_pred)   #Compare the values from the dataset and the predicted values.
print(f"Model Accuracy: {accuracy:.2f}")   #Print the model accuracy.

model_folder = 'models'   #Name of the folder storing the models.
os.makedirs(model_folder, exist_ok=True)   #Create a folder with the folder_name if it doesn't exist.
model_filename = 'iris_model.joblib'    #Name of the model file.
model_path = os.path.join(model_folder, model_filename)   #Join the name of the model folder and file to get the path of the model.
joblib.dump(model, model_path)   #Save the model in the folder.

print(f"\nModel saved to '{model_filename}.'")