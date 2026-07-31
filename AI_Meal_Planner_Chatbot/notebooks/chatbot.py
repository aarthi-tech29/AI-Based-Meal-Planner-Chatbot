#### Import Libraries
import pandas as pd
import joblib

from sklearn.metrics.pairwise import cosine_similarity
#### Load Dataset & Vectorizer
df = pd.read_csv("../dataset/cleaned/nlp_processed.csv")

vectorizer = joblib.load("../trained_models/tfidf_vectorizer.pkl")

tfidf_matrix = vectorizer.transform(df["Processed_Text"])
#### Recommendation Function
def recommend_recipe(user_query, top_n=5):

    # 1. First check for exact ingredient matches
    ingredient_matches = df[
        df["Ingredients"].str.contains(user_query, case=False, na=False)
    ]

    if not ingredient_matches.empty:
        recommendations = ingredient_matches[[
            "Recipe Name",
            "Cuisine",
            "Meal Type",
            "Diet Type",
            "Calories",
            "Protein",
            "Cooking Time"
        ]].head(top_n).copy()

        recommendations["Similarity Score"] = 1.000
        return recommendations

    # 2. Otherwise use TF-IDF similarity
    user_vector = vectorizer.transform([user_query.lower()])

    similarity = cosine_similarity(user_vector, tfidf_matrix).flatten()

    top_indices = similarity.argsort()[-top_n:][::-1]

    recommendations = df.iloc[top_indices][[
        "Recipe Name",
        "Cuisine",
        "Meal Type",
        "Diet Type",
        "Calories",
        "Protein",
        "Cooking Time"
    ]].copy()

    recommendations["Similarity Score"] = similarity[top_indices].round(3)

    return recommendations
#### Chatbot Function
def chatbot():

    print("=" * 60)
    print("🍽 AI Meal Planner Chatbot")
    print("=" * 60)

    print("\nExamples:")
    print("- vegetarian breakfast")
    print("- high protein dinner")
    print("- low calorie indian lunch")
    print("- pasta recipe")
    print("- quick snack")

    while True:

        query = input("\nYou : ")

        if query.lower() in ["exit", "quit", "bye"]:
            print("\nChatbot : Thank you! Have a healthy day! 😊")
            break

        recommendations = recommend_recipe(query)

        print("\nTop Recommended Meals:\n")

        print(recommendations.to_string(index=False))
#### Start the Chatbot
# print(recommend_recipe("vegetarian breakfast"))

# print(recommend_recipe("pasta recipe"))
# print(recommend_recipe("high protein dinner"))
# print(recommend_recipe("low calorie indian lunch"))

chatbot()


