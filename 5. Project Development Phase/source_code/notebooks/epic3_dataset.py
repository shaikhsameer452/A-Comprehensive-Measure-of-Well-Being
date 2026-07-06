# ============================================================
# EPIC 3: Dataset Download, Understanding & Visualization
# ============================================================

#Importing the dataset
Development = pd.read_csv("HDI.csv")

#Listing the first five rows of the dataset
Development.head()

# ---- Story 2: Understanding the Dataset ----
# Shape: 195 rows x 82 columns
Development.shape

# Unique Country Values
Development["Country"].unique()

# ---- Story 3: Data Visualization ----
# Use first 20 rows to avoid overcrowding
data1 = Development.head(20)

# Plot 1: Mean Years of Schooling vs HDI (Strip Plot)
g = sns.stripplot(x="Mean years of schooling", y="HDI", data=data1, jitter=True)
plt.xticks(rotation=90)
plt.title("Mean Years of Schooling vs HDI")
plt.show()

# Plot 2: Life Expectancy vs HDI (Strip Plot)
g = sns.stripplot(x="Life expectancy", y="HDI", data=data1, jitter=True)
plt.xticks(rotation=90)
plt.title("Life Expectancy vs HDI")
plt.show()

# Plot 3: Correlation Heatmap
heat = Development.iloc[:,[0,1,2,3,4,5,6,7,67]]
sns.heatmap(heat.corr())
