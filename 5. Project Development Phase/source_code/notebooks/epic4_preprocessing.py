# ============================================================
# EPIC 4: Data Preprocessing & Label Encoding
# ============================================================

from sklearn.preprocessing import LabelEncoder

# ---- Story 1: Selecting Variables ----
#Independent Variables
X = Development.iloc[:,[2,5,6,7,67]]
X = pd.DataFrame(X)

#Dependent Variable
y = Development.iloc[:,4].values
y = pd.DataFrame(y)

# ---- Story 2: Checking and Handling Null Values ----
#finding the sum of null values in the selected columns
X.isnull().sum()

# Fill null values using column mean
X = X.fillna(X.mean())

# ---- Story 3: Label Encoding ----
le = LabelEncoder()
X['Country'] = le.fit_transform(X['Country'])

# ---- Story 4: Dataset Ready for Training ----
print("Data preprocessing complete. X shape:", X.shape)
