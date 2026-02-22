import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("USA_Housing.csv")

# Remove Address column
df = df.drop("Address", axis=1)

# Split features and target
X = df.drop("Price", axis=1)
y = df["Price"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

# Accuracy
print("R2 Score:", r2_score(y_test, pred))