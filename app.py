from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

df = pd.read_csv("jobs.csv")

@app.route("/", methods=["GET", "POST"])
def home():

    recommendations = []

    if request.method == "POST":

        user_skills = request.form["skills"]

        if user_skills.strip():

            user_profile = user_skills.replace(",", " ")

            documents = [user_profile] + df["Skills"].tolist()

            vectorizer = TfidfVectorizer()

            tfidf_matrix = vectorizer.fit_transform(documents)

            user_vector = tfidf_matrix[0]

            job_vectors = tfidf_matrix[1:]

            scores = cosine_similarity(
                user_vector,
                job_vectors
            )

            df["Similarity Score"] = scores.flatten()

            recommendations = (
                df.sort_values(
                    by="Similarity Score",
                    ascending=False
                )
                .head(3)
                .to_dict("records")
            )

    return render_template(
        "index.html",
        recommendations=recommendations
    )

if __name__ == "__main__":
    app.run(debug=True)