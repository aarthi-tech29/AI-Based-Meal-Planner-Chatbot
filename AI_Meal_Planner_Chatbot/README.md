# 🍽 AI-Based Meal Planner Chatbot

## Project Overview

The AI-Based Meal Planner Chatbot is a Data Science and Natural Language Processing (NLP) project that recommends suitable meals based on user preferences, ingredients, diet type, cuisine, and nutritional information.

The system performs data preprocessing, exploratory data analysis (EDA), NLP preprocessing, TF-IDF vectorization, machine learning, and a content-based recommendation system. A Flask web application provides an interactive interface for users.

---

## Features

- Recipe Recommendation
- Natural Language Search
- Ingredient-Based Search
- Diet Type Filtering
- Cuisine-Based Recommendation
- Nutritional Information
- TF-IDF Vectorization
- Cosine Similarity Recommendation
- Responsive Flask Web Application

---

## Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Joblib
- HTML
- CSS

---

## Project Structure

```
AI_Meal_Planner_Chatbot/
│
├── dataset/
│   ├── raw/
│   └── cleaned/
│
├── notebooks/
│   ├── 01_Data_Loading.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_NLP_Preprocessing.ipynb
│   ├── 05_Feature_Engineering.ipynb
│   ├── 06_Model_Training.ipynb
│   ├── 07_Model_Comparison.ipynb
│   ├── 08_Recommendation_System.ipynb
│   └── 09_Chatbot_Testing.ipynb
│
├── trained_models/
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── static/
│   └── css/
│       └── style.css
│
├── outputs/
│
├── docs/
│
├── app.py
├── README.md
├── requirements.txt
└── Project_Report.pdf
```

---

## Dataset

The dataset contains approximately **600 recipes**.

### Attributes

- Recipe Name
- Ingredients
- Meal Type
- Diet Type
- Cuisine
- Calories
- Protein
- Carbohydrates
- Fat
- Fibre
- Cooking Time
- Cost Category
- Allergy Information
- Rating

---

## Machine Learning Workflow

1. Data Loading
2. Data Cleaning
3. Exploratory Data Analysis
4. NLP Preprocessing
5. TF-IDF Vectorization
6. Feature Engineering
7. Model Training
8. Recommendation System
9. Flask Deployment

---

## Machine Learning Models

- Linear Regression
- Random Forest Regressor

### Evaluation Metrics

- MAE
- MSE
- R² Score

---

## Recommendation Technique

The chatbot first searches for ingredient matches.

If no direct match is found, TF-IDF vectors and Cosine Similarity are used to recommend the most relevant recipes.

---

## Installation

Clone the repository

```bash
git clone <repository-url>
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Application

```bash
python app.py
```

Open your browser

```
http://127.0.0.1:5000
```

---

## Sample Queries

- Vegetarian Breakfast
- Paneer Recipe
- Chicken Curry
- High Protein Dinner
- Indian Lunch
- Low Calorie Meal
- Egg Breakfast
- Healthy Vegetarian Meal

---

## Future Enhancements

- User Login
- Cloud Deployment
- Voice Assistant
- Mobile Application
- Deep Learning Recommendation
- Nutrition API Integration
- Personalized Meal Plans

---

## Author

**Aarthi Sundar**

AI-Based Meal Planner Chatbot

Data Science | NLP | Machine Learning | Flask