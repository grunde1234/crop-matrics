# CROP RECOMMENDATION SYSTEM USING RANDOM FOREST
# This program predicts which crop to plant based on soil and climate conditions

# Step 1: Import the tools we need
import pandas as pd  # For reading and handling data
from sklearn.model_selection import train_test_split  # For splitting data into training and testing
from sklearn.ensemble import RandomForestClassifier  # The Random Forest algorithm
from sklearn.metrics import accuracy_score, classification_report  # For checking how well our model works
import numpy as np

print("=" * 60)
print("CROP RECOMMENDATION SYSTEM - RANDOM FOREST")
print("=" * 60)
print()

# Step 2: Load the data from CSV file
print("Step 1: Loading crop data...")
# Make sure your crop_data.csv file is in the same folder as this program
data = pd.read_csv('crop_data.csv')

print(f"Data loaded successfully! Total samples: {len(data)}")
print("\nFirst few rows of data:")
print(data.head())
print()

# Step 3: Prepare the data for training
print("Step 2: Preparing data for training...")

# Features (X) = the conditions we measure (Nitrogen, Phosphorus, etc.)
# Target (y) = what we want to predict (Crop type)
X = data[['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Rainfall']]
y = data['Crop']

print(f"Features (inputs): {list(X.columns)}")
print(f"Target (output): Crop types")
print(f"Unique crops in dataset: {list(y.unique())}")
print()

# Step 4: Split data into training and testing sets
print("Step 3: Splitting data into training (70%) and testing (30%) sets...")
# We use 70% of data to teach the model, 30% to test how well it learned
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print()

# Step 5: Create and train the Random Forest model
print("Step 4: Training the Random Forest model...")
print("(Random Forest creates many decision trees and combines their predictions)")

# Create the model with 100 decision trees
model = RandomForestClassifier(
    n_estimators=100,  # Number of trees in the forest
    random_state=42,   # For reproducible results
    max_depth=10       # Maximum depth of each tree
)

# Train the model
model.fit(X_train, y_train)
print("Model training complete!")
print()

# Step 6: Test the model
print("Step 5: Testing the model accuracy...")
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print()

# Show detailed results
print("Detailed Classification Report:")
print(classification_report(y_test, y_pred))
print()

# Step 7: Show feature importance
print("Step 6: Feature Importance (which factors matter most):")
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

for idx, row in feature_importance.iterrows():
    print(f"  {row['Feature']}: {row['Importance']:.4f}")
print()

# Step 8: Make predictions with new data
print("=" * 60)
print("DEMONSTRATION: Predicting crops for new conditions")
print("=" * 60)
print()

# Example 1
print("Example 1:")
new_condition_1 = [[85, 55, 42, 21.0, 200]]  # High nutrients, moderate temp, high rainfall
prediction_1 = model.predict(new_condition_1)
print(f"Conditions: N=85, P=55, K=42, Temp=21°C, Rainfall=200mm")
print(f"Recommended Crop: {prediction_1[0]}")
print()

# Example 2
print("Example 2:")
new_condition_2 = [[30, 20, 30, 35.0, 45]]  # Low nutrients, high temp, low rainfall
prediction_2 = model.predict(new_condition_2)
print(f"Conditions: N=30, P=20, K=30, Temp=35°C, Rainfall=45mm")
print(f"Recommended Crop: {prediction_2[0]}")
print()

# Example 3
print("Example 3:")
new_condition_3 = [[50, 45, 35, 26.0, 95]]  # Medium values
prediction_3 = model.predict(new_condition_3)
print(f"Conditions: N=50, P=45, K=35, Temp=26°C, Rainfall=95mm")
print(f"Recommended Crop: {prediction_3[0]}")
print()

# Interactive prediction (optional - you can use this during Q&A)
print("=" * 60)
print("INTERACTIVE PREDICTION")
print("=" * 60)
print("You can now enter custom values to get crop recommendations!")
print()

try:
    print("Enter the following values:")
    n = float(input("Nitrogen (N): "))
    p = float(input("Phosphorus (P): "))
    k = float(input("Potassium (K): "))
    temp = float(input("Temperature (°C): "))
    rainfall = float(input("Rainfall (mm): "))
    
    custom_condition = [[n, p, k, temp, rainfall]]
    custom_prediction = model.predict(custom_condition)
    
    print()
    print(f"✓ Recommended Crop: {custom_prediction[0]}")
    print()
except:
    print("\nSkipping interactive prediction.")

print("=" * 60)
print("DEMO COMPLETE - Thank you!")
print("=" * 60)