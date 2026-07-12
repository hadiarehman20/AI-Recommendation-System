import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("jobs.csv")

# User input
user_skills = input(
    "Enter your skills separated by commas: "
)

user_profile = user_skills.replace(",", " ")

# Combine user profile with dataset
documents = [user_profile] + df["Skills"].tolist()

# TF-IDF
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

# User vector
user_vector = tfidf_matrix[0]

# Job vectors
job_vectors = tfidf_matrix[1:]

# Similarity calculation
scores = cosine_similarity(
    user_vector,
    job_vectors
)

# Save scores
df["Similarity Score"] = scores.flatten()

# Sort recommendations
recommendations = df.sort_values(
    by="Similarity Score",
    ascending=False
)

# Display results
print("\nTop 3 Recommendations:\n")

for index, row in recommendations.head(3).iterrows():
    print(
        row["Job Role"],
        "- Score:",
        round(row["Similarity Score"], 2)
    )