from flask import Flask, render_template, request
import pandas as pd
import joblib

from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load dataset
df = pd.read_csv("dataset/cleaned/nlp_processed.csv")

# Load TF-IDF vectorizer
vectorizer = joblib.load("trained_models/tfidf_vectorizer.pkl")

# Create TF-IDF matrix
tfidf_matrix = vectorizer.transform(df["Processed_Text"])

import re

INTENTS = {
    "meal_recommendation": ["meal", "recommend", "recipe", "food", "eat"],
    "breakfast": ["breakfast"],
    "lunch": ["lunch"],
    "dinner": ["dinner"],
    "ingredient": ["with", "using", "have"],
    "high_protein": ["high protein", "protein rich"],
    "low_calorie": ["low calorie", "low calorie meal", "diet"],
    "vegetarian": ["vegetarian", "veg"],
    "budget": ["budget", "cheap", "low cost"],
    "quick": ["quick", "fast", "under"],
    "allergy": ["allergy", "allergic", "avoid"],
    "daily_plan": ["meal plan", "daily plan"]
}

MEAL_TYPES = ["breakfast", "lunch", "dinner", "snack"]

DIETS = [
    "vegetarian",
    "vegan",
    "non-vegetarian",
    "eggetarian"
]

ALLERGIES = [
    "peanut",
    "dairy",
    "gluten",
    "soy",
    "egg",
    "fish",
    "shellfish",
    "tree nuts"
]


def extract_information(query):

    query = query.lower()

    extracted = {
        "intent": "Meal Recommendation",
        "meal_type": None,
        "diet": None,
        "goal": None,
        "cooking_time": None,
        "budget": None,
        "allergy": None,
        "ingredients": []
    }

    # Meal type
    for meal in MEAL_TYPES:
        if meal in query:
            extracted["meal_type"] = meal.title()

    # Diet
    for diet in DIETS:
        if diet in query:
            extracted["diet"] = diet.title()

    # Goals
    if "high protein" in query:
        extracted["goal"] = "High Protein"

    if "low calorie" in query:
        extracted["goal"] = "Low Calorie"

    # Cooking Time
    match = re.search(r'under\s*(\d+)', query)

    if match:
        extracted["cooking_time"] = int(match.group(1))

    # Budget

    if "budget" in query or "cheap" in query:
        extracted["budget"] = "Low"

    # Allergy

    for allergy in ALLERGIES:

        if allergy in query:

            extracted["allergy"] = allergy

        if f"without {allergy}" in query:

            extracted["allergy"] = allergy

        if f"avoid {allergy}" in query:

            extracted["allergy"] = allergy

        if f"no {allergy}" in query:

            extracted["allergy"] = allergy

    # Ingredients

    ingredient_list = [
        "rice","egg","onion","tomato","paneer","chicken","fish",
        "potato","carrot","broccoli","mushroom","cheese","milk",
        "tofu","spinach","corn","peas","beans","garlic","ginger",
        "capsicum","banana","apple","orange","quinoa","lentils",
        "bread","oats","noodles","pasta","shrimp","peanut"
    ]

    for ingredient in ingredient_list:
        if ingredient in query:
            extracted["ingredients"].append(ingredient)

    return extracted
def ingredient_match(user_ingredients, recipe_ingredients):

    recipe_list = [x.strip().lower() for x in recipe_ingredients.split(",")]

    matched = []
    missing = []

    for ing in user_ingredients:
        if ing in recipe_list:
            matched.append(ing)
        else:
            missing.append(ing)

    return matched, missing
def nutrition_summary(recipe):

    return {
        "Calories": recipe["Calories"],
        "Protein": recipe["Protein"],
        "Carbohydrates": recipe["Carbohydrates"],
        "Fat": recipe["Fat"],
        "Fibre": recipe["Fibre"]
    }


def recommend_recipe(user_query, top_n=5):

    info = extract_information(user_query)

    filtered_df = df.copy()

    # -------------------------
    # Meal Type Filter
    # -------------------------
    if info["meal_type"]:
        filtered_df = filtered_df[
            filtered_df["Meal Type"].str.lower() ==
            info["meal_type"].lower()
        ]

    # -------------------------
    # Diet Filter
    # -------------------------
    if info["diet"]:
        filtered_df = filtered_df[
            filtered_df["Diet Type"].str.lower() ==
            info["diet"].lower()
        ]

    # -------------------------
    # Cooking Time Filter
    # -------------------------
    if info["cooking_time"]:
        filtered_df = filtered_df[
            filtered_df["Cooking Time"] <= info["cooking_time"]
        ]

    # -------------------------
    # High Protein
    # -------------------------
    if info["goal"] == "High Protein":
        filtered_df = filtered_df[
            filtered_df["Protein"] >= 20
        ]

    # -------------------------
    # Low Calorie
    # -------------------------
    if info["goal"] == "Low Calorie":
        filtered_df = filtered_df[
            filtered_df["Calories"] <= 300
        ]

    # -------------------------
    # Budget Filter
    # -------------------------
    if info["budget"]:
        filtered_df = filtered_df[
            filtered_df["Cost Category"].str.lower() ==
            info["budget"].lower()
        ]

    # -------------------------
    # Allergy Filter
    # -------------------------
    if info["allergy"]:
        filtered_df = filtered_df[
            ~filtered_df["Allergy Information"]
            .str.contains(
                info["allergy"],
                case=False,
                na=False
            )
        ]

    # -------------------------
    # Ingredient Filter
    # -------------------------
    for ingredient in info["ingredients"]:
        filtered_df = filtered_df[
            filtered_df["Ingredients"]
            .str.contains(
                ingredient,
                case=False,
                na=False
            )
        ]

    # If nothing matches, use original dataset
    if filtered_df.empty:
        return [{
            "Recipe Name": "No recipes found",
            "Cuisine": "-",
            "Meal Type": "-",
            "Diet Type": "-",
            "Allergy Information": "-",
            "Calories": "-",
            "Protein": "-",
            "Cooking Time": "-",
            "Similarity Score": 0,
            "Matched Ingredients": "",
            "Missing Ingredients": "",
            "Reason": "Try removing one filter or search with a broader query such as 'vegetarian dinner' or 'breakfast under 20 minutes'.",
            "Nutrition": {
                "Calories": "-",
                "Protein": "-",
                "Carbohydrates": "-",
                "Fat": "-",
                "Fibre": "-"
            }
        }]
        # -------------------------
    # TF-IDF on Filtered Data
    # -------------------------

    filtered_indices = filtered_df.index

    filtered_tfidf = tfidf_matrix[filtered_indices]

    user_vector = vectorizer.transform([user_query.lower()])

    similarity = cosine_similarity(
        user_vector,
        filtered_tfidf
    ).flatten()

    top_indices = similarity.argsort()[-top_n:][::-1]

    recommendations = filtered_df.iloc[top_indices].copy()

    results = []

    for i, (_, row) in enumerate(recommendations.iterrows()):

        matched = []
        missing = []

        if info["ingredients"]:

            matched, missing = ingredient_match(
                info["ingredients"],
                row["Ingredients"]
            )

        reason = []

        # Diet
        if info["diet"]:
            reason.append(f"✓ {row['Diet Type']}")

        # Meal Type
        if info["meal_type"]:
            reason.append(f"✓ {row['Meal Type']}")

        # Goal
        if info["goal"] == "High Protein":
            reason.append("✓ High Protein")

        if info["goal"] == "Low Calorie":
            reason.append("✓ Low Calorie")

        # Cooking Time
        if info["cooking_time"]:
            reason.append(f"✓ Under {info['cooking_time']} mins")

        # Ingredients
        for ingredient in matched:
            reason.append(f"✓ Contains {ingredient}")

        nutrition = nutrition_summary(row)
        
        reason.append(f"✓ Protein Content: {row['Protein']} g")
        reason.append(f"✓ Calories: {row['Calories']} kcal")
        reason.append(f"✓ Cuisine: {row['Cuisine']}")

        results.append({

            "Recipe Name": row["Recipe Name"],

            "Cuisine": row["Cuisine"],

            "Meal Type": row["Meal Type"],

            "Diet Type": row["Diet Type"],

            "Calories": row["Calories"],

            "Protein": row["Protein"],
            "Allergy Information": (
                row["Allergy Information"]
                if pd.notna(row["Allergy Information"])
                else "None"
            ),
            

            "Cooking Time": row["Cooking Time"],

            "Similarity Score": round(similarity[top_indices[i]] * 100, 1),

            "Matched Ingredients": matched,

            "Missing Ingredients": missing,

            "Reason": "<br>".join(reason),

            "Nutrition": nutrition

        })

    return results

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/recommend", methods=["POST"])
def recommend():

    query = request.form["query"]

    results = recommend_recipe(query)

    return render_template(
        "result.html",
        query=query,
        results=results
    )


if __name__ == "__main__":
    app.run(debug=True)
    
    
# Pasta recipe
# Vegetarian breakfast
# Indian lunch
# High protein dinner
# Low calorie meal
# Chicken
# Egg
# Rice
# Tomato
# Healthy breakfast
# - vegetarian breakfast
# - high protein dinner
# - low calorie indian lunch
# - pasta recipe
# - quick snack

# Vegetarian breakfast
# Vegan dinner under 20 minutes
# Lunch with rice
# High protein vegan dinner
# Low calorie breakfast
# Cheap vegetarian lunch
# Breakfast without gluten
# Dinner without dairy
# Non-vegetarian lunch
# Vegan high protein breakfast