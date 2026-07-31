import pandas as pd
import joblib
import re

from sklearn.metrics.pairwise import cosine_similarity

# ==========================================================
# Load Dataset
# ==========================================================

df = pd.read_csv("../dataset/cleaned/nlp_processed.csv")

# ==========================================================
# Load TF-IDF Vectorizer
# ==========================================================

vectorizer = joblib.load("../trained_models/tfidf_vectorizer.pkl")

tfidf_matrix = vectorizer.transform(df["Processed_Text"])

# ==========================================================
# Chatbot Intents
# ==========================================================

INTENTS = {

    "meal_recommendation": [
        "meal",
        "recommend",
        "recipe",
        "food",
        "eat"
    ],

    "breakfast": [
        "breakfast"
    ],

    "lunch": [
        "lunch"
    ],

    "dinner": [
        "dinner"
    ],

    "ingredient": [
        "with",
        "using",
        "have"
    ],

    "high_protein": [
        "high protein",
        "protein rich"
    ],

    "low_calorie": [
        "low calorie",
        "diet",
        "diet food"
    ],

    "vegetarian": [
        "vegetarian",
        "veg"
    ],

    "budget": [
        "budget",
        "cheap",
        "low cost"
    ],

    "quick": [
        "quick",
        "fast",
        "under"
    ],

    "allergy": [
        "allergy",
        "allergic",
        "avoid",
        "without"
    ],

    "daily_plan": [
        "meal plan",
        "daily plan"
    ]
}

# ==========================================================
# Constants
# ==========================================================

MEAL_TYPES = [

    "breakfast",
    "lunch",
    "dinner",
    "snack"

]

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

INGREDIENTS = [

    "rice",
    "egg",
    "onion",
    "tomato",
    "paneer",
    "chicken",
    "fish",
    "potato",
    "carrot",
    "broccoli",
    "mushroom",
    "cheese",
    "milk",
    "tofu",
    "spinach",
    "corn",
    "peas",
    "beans",
    "garlic",
    "ginger",
    "capsicum",
    "banana",
    "apple",
    "orange",
    "quinoa",
    "lentils",
    "bread",
    "oats",
    "noodles",
    "pasta",
    "shrimp",
    "peanut"

]

# ==========================================================
# Extract Information
# ==========================================================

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

    # -----------------------
    # Meal Type
    # -----------------------

    for meal in MEAL_TYPES:

        if meal in query:

            extracted["meal_type"] = meal.title()

    # -----------------------
    # Diet
    # -----------------------

    for diet in DIETS:

        if diet in query:

            extracted["diet"] = diet.title()

    # -----------------------
    # Goal
    # -----------------------

    # High Protein
    if any(keyword in query for keyword in [
        "high protein",
        "high-protein",
        "protein rich",
        "protein-rich"
    ]):
        extracted["goal"] = "High Protein"

    # Low Calorie
    if any(keyword in query for keyword in [
        "low calorie",
        "low-calorie",
        "low calorie food",
        "low-calorie food"
    ]):
        extracted["goal"] = "Low Calorie"

    # -----------------------
    # Cooking Time
    # -----------------------

    match = re.search(r"under\s*(\d+)", query)

    if match:

        extracted["cooking_time"] = int(match.group(1))

    # -----------------------
    # Budget
    # -----------------------

    if "budget" in query or "cheap" in query:

        extracted["budget"] = "Low"

    # -----------------------
    # Allergy
    # -----------------------

    for allergy in ALLERGIES:
        if (
            f"without {allergy}" in query
            or f"avoid {allergy}" in query
            or f"no {allergy}" in query
            or f"allergic to {allergy}" in query
            or f"{allergy}-free" in query
        ):
            extracted["allergy"] = allergy

    # -----------------------
    # Ingredients
    # -----------------------

    for ingredient in INGREDIENTS:

        if ingredient in query:

            extracted["ingredients"].append(ingredient)

    return extracted
# ==========================================================
# Ingredient Matching
# ==========================================================

def ingredient_match(user_ingredients, recipe_ingredients):

    recipe_list = [
        x.strip().lower()
        for x in recipe_ingredients.split(",")
    ]

    matched = []
    missing = []

    for ingredient in user_ingredients:

        if ingredient in recipe_list:
            matched.append(ingredient)
        else:
            missing.append(ingredient)

    return matched, missing


# ==========================================================
# Nutrition Summary
# ==========================================================

def nutrition_summary(recipe):

    return {

        "Calories": recipe["Calories"],

        "Protein": recipe["Protein"],

        "Carbohydrates": recipe["Carbohydrates"],

        "Fat": recipe["Fat"],

        "Fibre": recipe["Fibre"]

    }


# ==========================================================
# Recommendation Function
# ==========================================================

def recommend_recipe(user_query, top_n=5):

    info = extract_information(user_query)
    # print("Goal:", info["goal"])
    # print("Query repr:", repr(user_query))
    fallback_used = False
    
    print("\nExtracted Information:")
    print(info)

    filtered_df = df.copy()

    # ------------------------------------------------------
    # Meal Type Filter
    # ------------------------------------------------------

    if info["meal_type"]:

        filtered_df = filtered_df[

            filtered_df["Meal Type"].str.lower()

            == info["meal_type"].lower()

        ]

    # ------------------------------------------------------
    # Diet Filter
    # ------------------------------------------------------

    if info["diet"]:

        filtered_df = filtered_df[

            filtered_df["Diet Type"].str.lower()

            == info["diet"].lower()

        ]

    # ------------------------------------------------------
    # Cooking Time
    # ------------------------------------------------------

    if info["cooking_time"]:

        filtered_df = filtered_df[

            filtered_df["Cooking Time"]

            <= info["cooking_time"]

        ]

    # ------------------------------------------------------
    # High Protein
    # ------------------------------------------------------

    if info["goal"] == "High Protein":

        filtered_df = filtered_df[

            filtered_df["Protein"] >= 20

        ]

    # ------------------------------------------------------
    # Low Calorie
    # ------------------------------------------------------

    if info["goal"] == "Low Calorie":

        filtered_df = filtered_df[

            filtered_df["Calories"] <= 300

        ]

    # ------------------------------------------------------
    # Budget Filter
    # ------------------------------------------------------

    if info["budget"]:

        filtered_df = filtered_df[

            filtered_df["Cost Category"].str.lower()

            == info["budget"].lower()

        ]

    # ------------------------------------------------------
    # Allergy Filter
    # ------------------------------------------------------

    if info["allergy"]:

        filtered_df = filtered_df[

            ~filtered_df["Allergy Information"]

            .str.contains(

                info["allergy"],

                case=False,

                na=False

            )

        ]

    # ------------------------------------------------------
    # Ingredient Filter
    # ------------------------------------------------------

    for ingredient in info["ingredients"]:

        filtered_df = filtered_df[

            filtered_df["Ingredients"]

            .str.contains(

                ingredient,

                case=False,

                na=False

            )

        ]

    # ------------------------------------------------------
    # No Recipes Found
    # ------------------------------------------------------

    if filtered_df.empty and info["ingredients"]:

        temp_df = df.copy()

        # Apply only non-ingredient filters
        if info["meal_type"]:
            temp_df = temp_df[
                temp_df["Meal Type"].str.lower()
                == info["meal_type"].lower()
            ]

        if info["diet"]:
            temp_df = temp_df[
                temp_df["Diet Type"].str.lower()
                == info["diet"].lower()
            ]

        if info["cooking_time"]:
            temp_df = temp_df[
                temp_df["Cooking Time"] <= info["cooking_time"]
            ]

        # Count matched ingredients
        temp_df["Match Count"] = temp_df["Ingredients"].apply(
            lambda x: sum(
                ing.lower() in x.lower()
                for ing in info["ingredients"]
            )
        )

        temp_df = temp_df.sort_values(
            by="Match Count",
            ascending=False
        )

        filtered_df = temp_df.head(top_n)
        fallback_used = True
        
        # print("Fallback used:", fallback_used)
        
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
            "Matched Ingredients": [],
            "Missing Ingredients": [],
            "Reason": "Try removing one filter or search with a broader query.",
            "Nutrition": {
                "Calories": "-",
                "Protein": "-",
                "Carbohydrates": "-",
                "Fat": "-",
                "Fibre": "-"
            }
    }]
    # ------------------------------------------------------
    # TF-IDF Similarity
    # ------------------------------------------------------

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
    
    # ==========================================================
    # Prepare Results
    # ==========================================================

    for i, (_, row) in enumerate(recommendations.iterrows()):

        matched = []
        missing = []

        if info["ingredients"]:

            matched, missing = ingredient_match(

                info["ingredients"],
                row["Ingredients"]

            )

        # ----------------------------------------
        # Recommendation Reason
        # ----------------------------------------
        # print("Fallback inside results:", fallback_used)
        reason = []
        
        if (
            info["ingredients"]
            and len(matched) < len(info["ingredients"])
        ):
            reason.append("ℹ No exact recipe matched all requested ingredients.")
            reason.append("ℹ Showing the closest matches instead.")

        if info["diet"]:
            reason.append(f"✓ {row['Diet Type']}")

        if info["meal_type"]:
            reason.append(f"✓ {row['Meal Type']}")

        if info["goal"] == "High Protein":
            reason.append("✓ High Protein")

        if info["goal"] == "Low Calorie":
            reason.append("✓ Low Calorie")

        if info["cooking_time"]:
            reason.append(
                f"✓ Under {info['cooking_time']} mins"
            )

        if info["budget"]:
            reason.append("✓ Budget Friendly")

        if info["allergy"]:
            reason.append(
                f"✓ Free from {info['allergy']}"
            )

        # Ingredient Match

        for ingredient in matched:

            reason.append(
                f"✓ Contains {ingredient}"
            )
        if info["ingredients"]:
                reason.append(
                    f"✓ Matched {len(matched)}/{len(info['ingredients'])} ingredients"
                )

        # Nutrition

        nutrition = nutrition_summary(row)

        reason.append(
            f"✓ Protein Content: {row['Protein']} g"
        )

        reason.append(
            f"✓ Calories: {row['Calories']} kcal"
        )

        reason.append(
            f"✓ Cuisine: {row['Cuisine']}"
        )

        results.append({

            "Recipe Name": row["Recipe Name"],

            "Cuisine": row["Cuisine"],

            "Meal Type": row["Meal Type"],

            "Diet Type": row["Diet Type"],

            "Allergy Information":
                row["Allergy Information"]
                if pd.notna(row["Allergy Information"])
                else "None",

            "Calories": row["Calories"],

            "Protein": row["Protein"],

            "Cooking Time": row["Cooking Time"],

            "Similarity Score":

                round(
                    similarity[top_indices[i]] * 100,
                    1
                ),

            "Matched Ingredients":

                matched,

            "Missing Ingredients":

                missing,

            "Reason":

                "\n".join(reason),

            "Nutrition":

                nutrition

        })

    return results
# ==========================================================
# Terminal Chatbot
# ==========================================================

def chatbot():

    print("=" * 70)
    print("🍽 AI-Based Meal Planner Chatbot")
    print("=" * 70)

    print("\nYou can ask questions like:")

    print("• Vegetarian breakfast")
    print("• High protein dinner")
    print("• Lunch with rice")
    print("• Low calorie lunch")
    print("• Cheap vegetarian dinner")
    print("• Breakfast without gluten")
    print("• Dinner without dairy")
    print("• Meal under 20 minutes")
    print("• Vegan high protein breakfast")
    print("• Rice egg onion tomato")

    print("\nType 'exit' to quit.\n")

    while True:

        query = input("You : ")

        if query.lower() in ["exit", "quit", "bye"]:

            print("\nChatbot : Thank you! Have a healthy day! 😊")

            break

        results = recommend_recipe(query)

        print("\n")

        for i, meal in enumerate(results, start=1):

            print("=" * 70)

            print(f"Recommendation #{i}")

            print("=" * 70)

            print("Recipe Name :", meal["Recipe Name"])

            print("Cuisine :", meal["Cuisine"])

            print("Meal Type :", meal["Meal Type"])

            print("Diet Type :", meal["Diet Type"])

            print("Cooking Time :", meal["Cooking Time"], "mins")

            print("Calories :", meal["Calories"], "kcal")

            print("Protein :", meal["Protein"], "g")

            print("Similarity :", meal["Similarity Score"], "%")

            print()

            print("Nutrition")

            print("----------------------------")

            print("Calories :", meal["Nutrition"]["Calories"])

            print("Protein :", meal["Nutrition"]["Protein"])

            print("Carbohydrates :", meal["Nutrition"]["Carbohydrates"])

            print("Fat :", meal["Nutrition"]["Fat"])

            print("Fibre :", meal["Nutrition"]["Fibre"])

            print()

            print("Matched Ingredients")

            print("----------------------------")

            if meal["Matched Ingredients"]:

                for ing in meal["Matched Ingredients"]:

                    print("✓", ing)

            else:

                print("None")

            print()

            print("Missing Ingredients")

            print("----------------------------")

            if meal["Missing Ingredients"]:

                for ing in meal["Missing Ingredients"]:

                    print("✗", ing)

            else:

                print("None")

            print()

            print("Recommendation Reason")

            print("----------------------------")

            print(meal["Reason"])

            print()

        print("=" * 70)


# ==========================================================
# Start Chatbot
# ==========================================================

if __name__ == "__main__":

    chatbot()
    
# Meal Recommendation
# Vegetarian breakfast
# High protein dinner
# Low calorie lunch
# Indian lunch

# Ingredient-Based
# Rice
# Rice egg onion tomato
# Meal with paneer
# Chicken recipe

# Cooking Time
# Breakfast under 20 minutes
# Dinner under 30 minutes
# Budget

# Cheap vegetarian lunch
# Budget dinner
# Allergy
# Breakfast without gluten
# Dinner without dairy

# Meal without peanut
# Diet
# Vegan breakfast
# Vegetarian dinner
# Non-vegetarian lunch

# Combined Queries
# Suggest a vegetarian high protein dinner under 30 minutes
# I have rice, egg, onion and tomato. Suggest a meal under 30 minutes.
# Low calorie vegetarian lunch without dairy
# Cheap vegan dinner under 20 minutes

# Exit
# exit