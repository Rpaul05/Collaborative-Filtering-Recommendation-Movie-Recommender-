# 🎬 Collaborative Filtering Recommendation – Movie Recommender

A movie recommendation system built using **Collaborative Filtering** and **Singular Value Decomposition (SVD)** to recommend movies based on user preferences and historical ratings.

The project uses **100,000 movie ratings from 943 users** to explore different recommendation techniques, including user-based filtering, item-based filtering, and matrix factorization.

It also implements an instant recommendation mechanism for brand-new users, allowing them to receive personalized suggestions without retraining the recommendation model.

The main objective is to understand how collaborative filtering can identify relationships between users and movies, predict missing ratings, and generate personalized movie recommendations.

---

## 🎯 Problem Statement

Movie platforms contain thousands of titles, making it difficult for users to discover movies that match their interests.

Traditional recommendation approaches often rely on movie popularity or manually selected genres. However, these approaches may not capture individual preferences effectively.

Collaborative Filtering addresses this problem by analyzing the preferences and rating patterns of multiple users.

The central idea is:

**Users who have similar preferences may enjoy similar movies, and movies that receive similar ratings from users may be related.**

This project explores different collaborative filtering techniques and compares their ability to predict ratings and generate useful recommendations.

### Questions Addressed

1. How can movie recommendations be generated from user-rating data?
2. How do user-based and item-based collaborative filtering differ?
3. Can matrix factorization identify hidden relationships between users and movies?
4. How accurately can different methods predict unseen movie ratings?
5. Does SVD improve the quality of personalized top-10 recommendations?
6. How does movie popularity compare with personalized recommendations?
7. How can recommendations be generated for users who have not previously rated any movies?
8. Can a new user's preferences be incorporated without retraining the entire model?

---

## 📊 Dataset Overview

The project uses movie-rating data containing:

- 100,000 ratings.
- 943 users.
- Movie information and genre metadata.
- A sparse user-item rating matrix.

The dataset contains ratings provided by users for movies they have watched.

### Dataset Information

| Property | Details |
|---|---|
| Dataset | MovieLens |
| Number of Ratings | 100,000 |
| Number of Users | 943 |
| Recommendation Type | Collaborative Filtering |
| Main Algorithm | Singular Value Decomposition |
| Selected SVD Factors | 5 |
| Rating Matrix Sparsity | 93.6% |
| Evaluation Approach | Held-out ratings |

### Understanding the User-Item Matrix

The rating data is represented as a user-item matrix.

- Rows represent users.
- Columns represent movies.
- Each observed entry represents a rating given by a user to a movie.
- Missing entries represent movies that a user has not rated.

A simplified example:

| User | Star Wars | Alien | Terminator | Titanic |
|---|---:|---:|---:|---:|
| User 1 | 5 | 5 | 4 | – |
| User 2 | 4 | 5 | 5 | 2 |
| User 3 | 2 | – | 1 | 5 |
| User 4 | 5 | 4 | 5 | – |

The actual dataset is considerably larger and more sparse.

### Understanding Sparsity

The user-item matrix has **93.6% missing entries**.

This means that most users have rated only a small fraction of the available movies.

Such sparsity is a major challenge for recommendation systems because there is limited direct information about many user-movie combinations.

Collaborative filtering and matrix factorization help discover patterns from the available ratings.

---

## 🧠 Recommendation System Architecture

The project compares multiple recommendation approaches before evaluating SVD as the main matrix factorization technique.

The implemented methods include:

1. Overall Mean Baseline
2. User and Movie Averages
3. User-Based Collaborative Filtering
4. Item-Based Collaborative Filtering
5. Singular Value Decomposition
6. Most Popular Movies

### 1. Overall Mean Baseline

The overall mean baseline predicts the same average rating for every user-movie combination.

It provides a simple reference point for evaluating whether more advanced recommendation methods are useful.

It does not consider individual user preferences or movie characteristics.

### 2. User and Movie Averages

This approach considers two important rating patterns:

- Some users generally give higher ratings than others.
- Some movies receive higher ratings than others.

The prediction uses the overall rating level together with user-specific and movie-specific effects.

A simplified formulation is:

\[
\hat r_{ui} = \mu + b_u + b_i
\]

Where:

- \(\hat r_{ui}\) is the predicted rating.
- \(\mu\) is the overall mean rating.
- \(b_u\) represents the user effect.
- \(b_i\) represents the movie effect.

Regularization is used to control the user and movie effects.

### 3. User-Based Collaborative Filtering

User-based collaborative filtering recommends movies by identifying users with similar rating patterns.

The general process is:

1. Identify users who have rated similar movies.
2. Measure similarity between users.
3. Find the most similar users.
4. Use their ratings to estimate the target user's preferences.
5. Recommend movies that the target user has not rated.

The underlying assumption is that users with similar historical preferences may enjoy similar movies.

### 4. Item-Based Collaborative Filtering

Item-based collaborative filtering identifies movies that receive similar ratings from users.

Instead of comparing users, it compares movies.

The general process is:

1. Identify movies with similar rating patterns.
2. Calculate movie-to-movie similarity.
3. Find movies related to those already liked by the user.
4. Estimate ratings for unseen movies.
5. Recommend the highest-ranked alternatives.

This method can work well when relationships between movies are relatively stable.

### 5. Singular Value Decomposition (SVD)

SVD is the main matrix factorization approach used in this project.

It represents users and movies in a lower-dimensional latent feature space.

Instead of working directly with the complete user-item rating matrix, SVD attempts to capture hidden patterns in the ratings using a smaller number of latent factors.

These factors may represent underlying preference patterns that influence how users rate movies.

The selected model uses **5 latent factors**.

---

## 📐 Understanding Singular Value Decomposition

Singular Value Decomposition is a matrix factorization technique that decomposes a matrix into lower-dimensional components.

For a user-item rating matrix \(R\), the general decomposition is:

\[
R = U\Sigma V^T
\]

Where:

- \(R\) represents the rating matrix.
- \(U\) represents user-side latent information.
- \(\Sigma\) contains singular values.
- \(V^T\) represents item-side latent information.

In practical recommendation systems, a low-rank approximation is used to represent the observed rating patterns.

### Latent Factor Representation

The predicted rating can be expressed using user and movie latent vectors:

\[
\hat r_{ui} = p_u^T q_i
\]

Where:

- \(p_u\) represents the latent vector of user \(u\).
- \(q_i\) represents the latent vector of movie \(i\).
- The dot product estimates the preference of user \(u\) for movie \(i\).

The model uses five latent factors in the selected configuration.

These factors help capture hidden relationships that may not be directly represented by movie genres or individual ratings.

### Why SVD?

- Discovers latent relationships between users and movies.
- Reduces the dimensionality of the rating matrix.
- Helps estimate missing user-movie ratings.
- Supports personalized recommendations.
- Can identify preference patterns beyond direct user similarity.
- Provides a compact representation of the rating data.

---

## 🆕 Recommendations for New Users

One important feature of this project is its ability to generate recommendations for brand-new users.

This addresses the **cold-start problem**.

### What Is the Cold-Start Problem?

A recommendation system normally relies on historical user interactions.

However, a new user has no previous ratings.

Without rating information, the system cannot directly identify that user's preferences using conventional collaborative filtering.

This is known as the user cold-start problem.

### New User Recommendation Strategy

The project provides an instant recommendation function:

`recommend_for_new_user()`

Instead of retraining the SVD model, the system uses a new user's supplied ratings to project their preferences into the existing latent factor space.

The resulting user representation can then be used to estimate ratings for movies the user has not rated.

This allows the existing recommendation model to be reused.

### Example

```python
recommend_for_new_user({
    "Star Wars": 5,
    "Terminator, The": 5,
    "Alien (1979)": 5,
    "English Patient": 1
})
```

### Example Recommendation Output

A user who strongly likes science-fiction movies and dislikes a particular romantic drama receives recommendations such as:

1. Return of the Jedi
2. Raiders of the Lost Ark
3. Terminator 2

The recommendations reflect the preference information supplied by the new user.

### Advantages

- No complete model retraining is required.
- Recommendations can be generated immediately.
- Users can provide a small number of initial ratings.
- Recommendations can become more personalized as additional ratings are supplied.
- The existing movie and latent factor representations can be reused.

### Important Distinction

The system does not require the new user to have historical ratings in the original training dataset.

It uses the supplied movie ratings to estimate a representation compatible with the already-trained model.

This is different from retraining SVD using the entire rating matrix.

---

## 📈 Model Evaluation and Results

The models are evaluated using held-out ratings.

The objective is to compare their ability to predict unseen ratings and generate useful top-10 recommendations.

### Train, Validation, and Test Split

The dataset is divided on a per-user basis:

| Dataset Portion | Percentage | Purpose |
|---|---:|---|
| Training | 70% | Train recommendation models |
| Validation | 10% | Select model settings |
| Test | 20% | Evaluate final performance |

This allows the models to learn from historical ratings while preserving unseen ratings for evaluation.

### Evaluation Metrics

The project uses RMSE, MAE, and Precision@10.

#### 1. Root Mean Squared Error (RMSE)

RMSE measures the square root of the average squared difference between actual and predicted ratings.

\[
RMSE =
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}
(r_i-\hat r_i)^2
}
\]

Where:

- \(r_i\) is the actual rating.
- \(\hat r_i\) is the predicted rating.
- \(n\) is the number of evaluated ratings.

A lower RMSE indicates more accurate rating predictions, with larger errors receiving greater penalty.

#### 2. Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted ratings.

\[
MAE =
\frac{1}{n}
\sum_{i=1}^{n}
|r_i-\hat r_i|
\]

A lower MAE indicates that predictions are closer to actual ratings on average.

#### 3. Precision@10

Precision@10 measures the proportion of recommended movies in the top-10 list that are relevant according to the project's evaluation criterion.

\[
Precision@10 =
\frac{\text{Relevant movies in top 10}}
{10}
\]

It evaluates recommendation quality rather than only rating prediction accuracy.

A higher Precision@10 indicates that a larger proportion of the top-10 recommendations are relevant.

### Model Comparison

| Method | RMSE | MAE | Precision@10 |
|---|---:|---:|---:|
| Overall Mean | 1.126 | 0.944 | – |
| User + Movie Averages | 0.945 | 0.746 | 7.2% |
| User-Based Filtering | 0.927 | 0.724 | 6.2% |
| **Item-Based Filtering** | **0.912** | **0.711** | 8.1% |
| SVD (5 Factors) | 0.925 | 0.725 | **11.1%** |
| Most Popular Movies | – | – | 13.1% |

### Key Results and Observations

**1. Item-Based Filtering Predicts Ratings Most Accurately**

Item-based collaborative filtering achieves:

- RMSE: 0.912
- MAE: 0.711

It performs better than the other evaluated personalized methods for predicting individual ratings.

**2. SVD Produces the Best Personalized Top-10 Recommendations**

SVD achieves a Precision@10 of 11.1%.

This is higher than the other personalized recommendation methods:

- User + Movie Averages: 7.2%
- User-Based Filtering: 6.2%
- Item-Based Filtering: 8.1%

This demonstrates that the best method for predicting individual ratings is not necessarily the best method for generating recommendation lists.

**3. Popularity Is a Strong Baseline**

The most popular movies achieve a Precision@10 of 13.1%.

This is higher than the personalized SVD result.

However, the popularity-based approach recommends the same 52 movies to everyone.

SVD uses a larger collection of 171 movies and generates recommendations based on individual user preferences.

Therefore, popularity provides a useful reference point, but it does not provide the same level of personalization.

**4. SVD Provides a Useful Balance**

Although SVD does not achieve the lowest RMSE or MAE, it provides the strongest top-10 performance among the personalized methods.

This makes it useful when the main objective is to generate personalized recommendation lists rather than predict individual ratings as accurately as possible.

**5. Different Evaluation Metrics Produce Different Winners**

The results highlight an important distinction:

- Item-based filtering is strongest for rating prediction.
- SVD is strongest among personalized methods for top-10 recommendations.
- Popularity performs strongly as a non-personalized recommendation baseline.

The best algorithm therefore depends on the actual recommendation objective.

---

## 📊 Visualizations

The project includes visualizations to compare model performance and understand SVD tuning.

### 1. Model Comparison

This visualization compares the recommendation approaches using their evaluation metrics.

It helps identify the differences between rating prediction performance and top-10 recommendation quality.

![Model Comparison](images/model_comparison.png)

### 2. SVD Tuning

This visualization shows the SVD tuning results and helps understand the effect of the number of latent factors on model performance.

![SVD Tuning](images/svd_tuning.png)

---

## 🔄 Project Workflow

The project follows a structured workflow covering data cleaning, exploratory analysis, matrix construction, model training, hyperparameter tuning, evaluation, and recommendation generation.

### Step 1: Data Quality Checks

- Load the movie-rating dataset.
- Inspect user and movie identifiers.
- Check for duplicate or inconsistent movie entries.
- Identify movies listed under multiple IDs.
- Merge 18 films that were listed under two different IDs.

**Objective:** Ensure consistent movie identification before constructing the user-item matrix.

### Step 2: Exploratory Data Analysis

Analyze the dataset to understand its structure and rating patterns.

Important analyses include:

- Rating distribution.
- Number of ratings per user.
- Number of ratings per movie.
- User-item matrix sparsity.
- Long-tail distribution of movie popularity.
- Movie genre distribution.

The analysis identifies that approximately 93.6% of the user-item matrix is empty.

**Objective:** Understand the rating patterns and sparsity challenges before model development.

### Step 3: Train, Validation, and Test Split

The dataset is divided separately for each user:

- 70% training data.
- 10% validation data.
- 20% test data.

The training portion is used to learn user and movie relationships.

The validation portion is used to select model settings.

The test portion is reserved for final evaluation.

**Objective:** Evaluate recommendation performance using ratings that were not used for training.

### Step 4: User-Item Matrix Construction

- Create the user-item rating matrix.
- Represent users as rows.
- Represent movies as columns.
- Preserve missing ratings.
- Center the matrix using regularized user and movie effects.

**Objective:** Prepare the rating data for collaborative filtering and matrix factorization.

### Step 5: Model Training

Train and compare the following approaches:

1. Overall mean baseline.
2. User and movie averages.
3. User-based collaborative filtering.
4. Item-based collaborative filtering.
5. SVD matrix factorization.
6. Most popular movies.

**Objective:** Establish baseline performance and compare different recommendation strategies.

### Step 6: SVD Hyperparameter Tuning

- Experiment with the number of latent factors.
- Evaluate performance on the validation set.
- Compare the resulting recommendation quality.
- Select the five-factor configuration.

**Objective:** Identify an appropriate low-dimensional representation of the rating matrix.

### Step 7: Model Evaluation

Evaluate the trained models using:

- RMSE.
- MAE.
- Precision@10.
- Recall@10.

Compare the methods to identify their strengths and weaknesses.

**Objective:** Measure both rating prediction accuracy and recommendation-list quality.

### Step 8: Recommendation Generation

Implement recommendation functionality for:

- Existing users with historical ratings.
- Brand-new users providing initial ratings.

For new users, project their supplied preferences into the existing latent factor space without retraining the entire SVD model.

**Objective:** Make the recommendation system usable for both existing and new users.

### Workflow Summary

```text
                MovieLens Dataset
                        |
                        v
                Data Quality Checks
                        |
                        v
              Exploratory Data Analysis
                        |
                        v
             Train / Validation / Test
                 70% / 10% / 20%
                        |
                        v
               User-Item Matrix
                        |
                        v
             Matrix Centering and
             Regularized User/Movie Effects
                        |
                        v
               Model Development
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
      User-Based    Item-Based       SVD
      Filtering     Filtering    (5 Factors)
          |             |             |
          +-------------+-------------+
                        |
                        v
                Model Evaluation
                        |
                        v
              Hyperparameter Tuning
                        |
                        v
              Personalized Recommendations
                        |
             +----------+----------+
             |                     |
             v                     v
        Existing Users         New Users
             |                     |
             v                     v
       Historical Ratings   Initial User Ratings
                                   |
                                   v
                           Latent Projection
                                   |
                                   v
                         Instant Recommendations
```

---

## 💡 Key Insights

### 1. Matrix Sparsity Is a Major Recommendation Challenge

With 93.6% of the user-item matrix empty, most user-movie combinations do not have an observed rating.

This makes direct rating prediction difficult.

Matrix factorization helps address this by learning compact latent representations from the available observations.

### 2. Item-Based Filtering Is Strong for Rating Prediction

Item-based collaborative filtering achieves the lowest RMSE and MAE.

This suggests that relationships between movies provide useful information for predicting how users may rate unseen movies.

### 3. SVD Is Stronger for Personalized Recommendation Lists

SVD achieves the highest Precision@10 among the personalized methods.

Its latent factor representation captures patterns that help generate relevant top-10 movie recommendations.

### 4. Popularity Is Difficult to Beat

The popularity baseline achieves 13.1% Precision@10, exceeding the personalized SVD result.

This highlights the importance of popularity in movie recommendation datasets.

However, popularity alone cannot adapt recommendations to individual interests.

### 5. Rating Prediction and Recommendation Quality Are Different Objectives

A model that predicts ratings accurately does not necessarily generate the best recommendation list.

Item-based filtering wins on RMSE and MAE, while SVD wins among personalized approaches on Precision@10.

The choice of algorithm should depend on the intended application.

### 6. New Users Can Receive Recommendations Without Full Retraining

By projecting supplied ratings into the existing latent factor space, the system can generate recommendations for new users.

As users provide more ratings, their preference representations can become more informative.

---

## 🗂️ Project Structure

The repository is organized into directories for dataset documentation, notebooks, visualizations, and dependency management.

```text
Collaborative-Filtering-Movie-Recommender/
│
├── data/
│   └── README.md
│       └── Instructions for obtaining the MovieLens dataset
│
├── notebooks/
│   └── movie_recommender.ipynb
│
├── images/
│   ├── model_comparison.png
│   └── svd_tuning.png
│
├── requirements.txt
│
└── README.md
```

### Directory Description

| Directory / File | Description |
|---|---|
| `data/` | Contains dataset instructions and information about obtaining the required data. |
| `data/README.md` | Explains how to obtain and prepare the MovieLens dataset. |
| `notebooks/` | Contains the Jupyter Notebook implementing the recommendation system. |
| `movie_recommender.ipynb` | Performs data cleaning, EDA, collaborative filtering, SVD training, evaluation, and recommendation generation. |
| `images/` | Contains model comparison and SVD tuning visualizations. |
| `requirements.txt` | Lists the Python dependencies required to run the project. |
| `README.md` | Provides project documentation, methodology, results, and conclusions. |

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data loading, cleaning, manipulation, and analysis |
| NumPy | Numerical operations and matrix computations |
| SciPy | Sparse matrix operations and scientific computing |
| Scikit-learn | Data preprocessing, similarity calculations, and evaluation utilities |
| Matplotlib | Data visualization and plotting |
| Seaborn | Statistical visualization and exploratory data analysis |
| Jupyter Notebook | Interactive development and experimentation |

---

## 🚀 Getting Started

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Obtain the Dataset

The original MovieLens dataset is not included in this repository because its licensing terms do not permit redistribution through this project.

Refer to:

`data/README.md`

Follow the instructions provided there to obtain the required dataset and place the files in the expected directory.

### 3. Install Dependencies

Ensure Python and pip are installed.

Install the required libraries:

```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook

Start the recommendation notebook:

```bash
jupyter notebook notebooks/movie_recommender.ipynb
```

### 5. Execute the Notebook

Run the notebook cells in order.

The notebook performs:

1. Dataset loading and quality checks.
2. Exploratory data analysis.
3. Train, validation, and test splitting.
4. User-item matrix construction.
5. Collaborative filtering model training.
6. SVD factor tuning.
7. Model evaluation.
8. Recommendation generation for existing and new users.

### 6. Generate Recommendations for a New User

After executing the notebook, use the new-user recommendation function:

```python
recommend_for_new_user({
    "Star Wars": 5,
    "Terminator, The": 5,
    "Alien (1979)": 5,
    "English Patient": 1
})
```

The function uses the supplied preferences to generate recommendations using the existing trained model.

---

## 🎯 Project Objectives

- Build a movie recommendation system using collaborative filtering.
- Analyze 100,000 movie ratings from 943 users.
- Explore user-item matrix construction and sparsity.
- Implement user-based collaborative filtering.
- Implement item-based collaborative filtering.
- Develop a matrix factorization model using SVD.
- Explore latent factor representations.
- Compare rating prediction and top-10 recommendation performance.
- Tune the number of SVD latent factors.
- Evaluate models using RMSE, MAE, and Precision@10.
- Compare personalized recommendations with movie popularity.
- Generate recommendations for existing users.
- Address the new-user cold-start problem.
- Project new-user preferences into an existing latent factor space.
- Generate instant personalized recommendations without full model retraining.

---

## ⚠️ Limitations and Considerations

Although the project demonstrates several collaborative filtering techniques, there are limitations to consider.

### 1. User Cold-Start Limitations

A completely new user has no historical ratings.

The new-user recommendation function addresses this by accepting initial ratings.

However, recommendation quality still depends on the number and quality of ratings supplied.

### 2. Movie Cold-Start Problem

A newly added movie may not have enough rating information to establish reliable relationships with existing users and movies.

The current SVD approach primarily relies on historical rating patterns.

Additional content-based information, such as genres, cast, and descriptions, could help address this problem.

### 3. Sparse Rating Matrix

Approximately 93.6% of the user-item matrix is empty.

This limits the amount of direct information available for learning user preferences and movie relationships.

### 4. Popularity Bias

Popular movies receive more ratings and may dominate recommendation results.

The popularity baseline performs strongly in this dataset, demonstrating that popularity is an important factor.

However, recommending popular movies alone may reduce discovery of less popular titles.

### 5. Limited Dataset Size

The project uses 100,000 ratings from 943 users.

A larger and more diverse dataset could provide additional information and improve the generalizability of the recommendation models.

### 6. Latent Factors Are Not Directly Interpretable

SVD captures hidden relationships through numerical latent factors.

These factors can represent underlying preference patterns, but they do not necessarily correspond to clearly identifiable concepts such as genre or director.

### 7. Evaluation Depends on the Relevance Definition

RMSE and MAE measure rating prediction accuracy, while Precision@10 evaluates recommendation-list relevance.

Different evaluation metrics may favor different models.

Therefore, model selection should reflect the intended recommendation objective.

### 8. Recommendations Are Not Guaranteed Preferences

A predicted high rating does not guarantee that a user will enjoy a particular movie.

Recommendations are estimates based on historical patterns and supplied preferences.

---

## 📌 Project Information

| Category | Details |
|---|---|
| Project Name | Collaborative Filtering Recommendation – Movie Recommender |
| Domain | Recommendation Systems |
| Problem Type | Personalized Movie Recommendation |
| Dataset | MovieLens |
| Number of Ratings | 100,000 |
| Number of Users | 943 |
| Matrix Sparsity | 93.6% |
| Main Algorithm | Singular Value Decomposition |
| Selected Latent Factors | 5 |
| Other Algorithms | User-Based and Item-Based Collaborative Filtering |
| Baseline Methods | Overall Mean, User + Movie Averages, Movie Popularity |
| Train/Validation/Test Split | 70% / 10% / 20% per user |
| Best RMSE | 0.912 – Item-Based Filtering |
| Best MAE | 0.711 – Item-Based Filtering |
| Best Personalized Precision@10 | 11.1% – SVD |
| Popularity Precision@10 | 13.1% |
| New-User Support | Yes |
| Main Evaluation Metrics | RMSE, MAE, Precision@10 |
| Main Objective | Generate personalized movie recommendations from historical ratings |

---

## 📄 Conclusion

This project demonstrates how collaborative filtering and matrix factorization can be used to build a personalized movie recommendation system.

Using 100,000 ratings from 943 users, multiple recommendation approaches are implemented and compared.

The results show that item-based collaborative filtering provides the most accurate individual rating predictions, achieving an RMSE of 0.912 and an MAE of 0.711.

However, SVD with five latent factors achieves the highest Precision@10 among the personalized methods, at 11.1%.

The project also demonstrates that popularity is a strong baseline, achieving 13.1% Precision@10, although it recommends the same 52 movies to everyone rather than adapting to individual preferences.

An additional feature addresses the new-user cold-start problem by projecting supplied movie ratings into the existing SVD latent factor space.

This allows new users to receive recommendations immediately without retraining the complete model.

Overall, the project highlights an important principle of recommendation systems:

**Accurate rating prediction and effective personalized recommendation are related but different objectives.**

The most suitable algorithm depends on whether the goal is to predict individual ratings accurately, generate relevant recommendation lists, or support new users with limited historical information.

---

## 📄 License and Dataset Attribution

The MovieLens dataset is subject to its own licensing and usage conditions.

The dataset is intentionally not redistributed through this repository.

Refer to `data/README.md` for instructions on obtaining the original dataset and reviewing its applicable terms.

Preserve the original dataset attribution, copyright notices, and applicable license requirements.

---

**Project Focus:** Collaborative Filtering | Movie Recommendation | Singular Value Decomposition | Matrix Factorization | User-Based Filtering | Item-Based Filtering | Cold-Start Problem | Python | Machine Learning
