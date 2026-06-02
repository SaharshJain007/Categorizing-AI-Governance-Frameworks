import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1. LOAD DATA
# Make sure the path matches your environment
path = r'C:\Users\Dell\Downloads\archive (2)\AI_index_db.csv'
data = pd.read_csv(path)

# 2. DATA CLEANING & PREPARATION
# We only want the 7 core pillars for clustering to avoid "cheating" with the Total Score
# Adjust these names if your CSV column headers are slightly different
pillars = ['Talent', 'Infrastructure', 'Operating Environment', 'Research', 
           'Development', 'Commercial', 'Government Strategy']

# Ensure only numerical pillars are used
X = data[pillars]

# Identify and handle missing values if any
X = X.fillna(X.mean())

# Standardizing is mandatory for K-Means
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. UNSUPERVISED LEARNING: K-MEANS
# Elbow Method to justify your choice of clusters
from yellowbrick.cluster import KElbowVisualizer
model = KMeans(random_state=42)
visualizer = KElbowVisualizer(model, k=(1,11))
visualizer.fit(X_scaled)        # Fit the data to the visualizer
visualizer.show()               # Finalize and render the figure

# Based on the elbow, let's use 4 clusters 
n_clusters = 4 
kmeans_final = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42)
data['Power_Block'] = kmeans_final.fit_predict(X_scaled)

print(f"Silhouette Score for {n_clusters} clusters: {silhouette_score(X_scaled, data['Power_Block']):.4f}")

# 4. SUPERVISED LEARNING: DECISION TREE (The "Explainer")
# We use the clusters we just created as the 'Target' (y)
y = data['Power_Block']

# Train a Decision Tree to find the "Rules" of the Power Blocks
dtree = DecisionTreeClassifier(max_depth=3, random_state=42)
dtree.fit(X_scaled, y)

# 5. RESULTS & VISUALIZATIONS FOR POSTER

# A. FEATURE IMPORTANCE (Which pillar defines the blocks?)
plt.figure(figsize=(10, 6))
feat_importances = pd.Series(dtree.feature_importances_, index=pillars)
feat_importances.nlargest(7).plot(kind='barh', color='teal')
plt.title('Feature Importance: Which Pillar Most Influences Cluster Placement?')
plt.xlabel('Importance Score')
plt.show()

# B. THE DECISION TREE MAP (Your Logic Flowchart)
plt.figure(figsize=(24, 12))
plot_tree(dtree, 
          feature_names=pillars, 
          class_names=[f'Block {i}' for i in range(n_clusters)], 
          filled=True, 
          fontsize=12)
plt.title('Logic Map for Global AI Power Blocks')
plt.tight_layout()
plt.show()

# C. CLUSTER PROFILING (To name your clusters)
# This table shows the average score of each pillar per cluster
cluster_profile = data.groupby('Power_Block')[pillars].mean()
print("\n--- Average Scores per Power Block ---")
print(cluster_profile)

# D. GEOGRAPHIC DISTRIBUTION (For the 'Communication' rubric)
print("\n--- Countries in each Power Block ---")
for i in range(n_clusters):
    countries = data[data['Power_Block'] == i]['Country'].values
    print(f"Block {i}: {', '.join(countries[:10])}...") # Showing first 10 for brevity

    # --- ADDITION D: CORRELATION HEATMAP ---
plt.figure(figsize=(10, 8))
correlation_matrix = X.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Between AI Pillars')
plt.show()

# --- ADDITION E: RADAR CHART (Spider Plot) ---
from math import pi

# 1. Define your professional names in the exact order of your Power_Block numbers (0, 1, 2, 3)
# Based on our analysis: 0=Challengers, 1=Adopters, 2=Superpower, 3=Nascent
block_names = [
    'The Strategic Challengers', 
    'The Supportive Adopters', 
    'The Global Superpower', 
    'The Nascent Ecosystems'
]

# Prepare the data
categories = list(cluster_profile.columns)
N = len(categories)

# Create the angles for each pillar
angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1]

plt.figure(figsize=(12, 12))
ax = plt.subplot(111, polar=True)

# Professional colors
colors = ['teal', 'orange', 'purple', 'green']

for i in range(len(cluster_profile)):
    values = cluster_profile.iloc[i].values.flatten().tolist()
    values += values[:1]
    
    # Use the block_names list for the label instead of f'Block {i}'
    ax.plot(angles, values, linewidth=2, linestyle='solid', label=block_names[i], color=colors[i])
    ax.fill(angles, values, color=colors[i], alpha=0.1)

# Add pillar labels
plt.xticks(angles[:-1], categories, color='grey', size=10)
plt.title('The DNA of Global AI Power Blocks', size=20, y=1.1)

# Legend placement
plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1), fontsize=12)
plt.show() 

# 1. Get the count of countries in each block
block_counts = data['Power_Block'].value_counts().sort_index()

print("--- Total Countries per Power Block ---")
for i, count in enumerate(block_counts):
    print(f"Block {i}: {count} countries")

# 2. Percentage distribution (useful for your poster)
percentage = (block_counts / len(data)) * 100
print("\n--- Percentage Distribution ---")
print(percentage)
