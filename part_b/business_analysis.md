### Part B: Business Case Analysis

## B1. Problem Formulation

(a) Machine Learning Formulation

This problem can be framed as a supervised machine learning problem where the goal is to predict how well a promotion will perform at a store.

The target variable in this case is items_sold, which represents the total number of products sold during a promotion period.

The input features can include store-related factors such as store size and location type (urban, semi-urban, rural), promotion type (Flat Discount, BOGO, etc.), time-based features like month or festival periods, and external factors such as competition density and customer footfall.

This is a regression problem because the target variable (items_sold) is a continuous numerical value. The objective is to estimate the expected number of items sold under different conditions, rather than assigning categories.

----------------------------------------------

(b) Why Items Sold is a Better Target

Using total sales revenue as a performance metric can be misleading because it is influenced by product prices. For example, a promotion that sells fewer high-priced items may generate more revenue than one that sells a larger number of lower-priced items.

In contrast, items sold directly reflects customer response to promotions, making it a more reliable measure of promotion effectiveness. It helps the business understand which promotion drives higher demand and engagement across different stores.

This illustrates a broader principle in machine learning: the target variable should closely align with the business objective. Choosing the right target ensures that the model optimizes for meaningful outcomes rather than indirect or misleading metrics.

----------------------------------------------------

(c) Alternative Modelling Strategy

Instead of using a single global model for all stores, a better approach would be to use a segmented or hierarchical modelling strategy.

For example, separate models can be built for different location types (urban, semi-urban, rural), or store clusters based on similar characteristics. This allows the model to capture differences in customer behavior and promotion effectiveness across regions.

Another approach could be to include store-specific features or use models that can learn store-level variations.

This strategy is more effective because stores in different locations respond differently to the same promotion, and a single global model may fail to capture these variations, leading to less accurate predictions.

==========================================================================

## B2. Data and EDA Strategy

(a) Data Joining and Dataset Design

The data comes from four different tables: transactions, store attributes, promotion details, and calendar. These tables would first need to be combined into a single dataset before modelling.

The transactions table would act as the base table since it contains the actual sales records. It can be joined with the store attributes table using store_id to bring in information such as store size and location type. The promotion details table can be joined using a promotion identifier or date to include the type of promotion applied. Finally, the calendar table can be joined using the transaction date to add features like weekend and festival indicators.

The final modelling dataset should have a grain of one row per store per day (or per store per promotion period, depending on data availability). This ensures that each row represents a meaningful unit for prediction.

Before modelling, aggregation would be required. For example:

Total items_sold per store per day
Average or total basket size
Count of transactions (to represent footfall)
Indicators for whether a promotion was active

These aggregations help convert raw transactional data into structured features suitable for modelling.

-------------------------------------------------------------------------------

(b) Exploratory Data Analysis (EDA)

Before building a model, several analyses should be performed to understand the data:

Distribution of Items Sold (Histogram)
This helps identify whether the target variable is skewed or contains outliers. If the distribution is highly skewed, transformations like log scaling may be considered.
Items Sold by Promotion Type (Bar Chart / Box Plot)
This shows how different promotions perform. It helps identify which promotions are generally more effective and whether some promotions have high variability.
Sales Trends Over Time (Line Chart)
Plotting items sold over time helps detect seasonality, trends, and spikes during festivals or weekends. This insight supports creating time-based features like month or festival indicators.
Correlation Heatmap
This helps understand relationships between numerical features such as competition density, basket size, and items sold. Strong correlations can guide feature selection and reduce redundancy.
Items Sold by Store Type (Box Plot) (extra strong point)
Comparing urban, semi-urban, and rural stores helps identify whether location significantly affects performance, which may justify separate models or interaction features.

The findings from EDA would guide feature engineering, such as creating interaction terms, handling skewed variables, or segmenting the data for better modelling.

-------------------------------------------------------------------------------------------

(c) Handling Imbalance in Promotions

If 80% of transactions occur without any promotion, the dataset is highly imbalanced. This can cause the model to become biased toward non-promotion scenarios and may fail to accurately learn the impact of different promotions.

To address this:

Ensure promotion-related features are clearly encoded
Consider sampling techniques (e.g., oversampling promotion cases or undersampling non-promotion cases)
Use evaluation metrics carefully to check performance specifically on promotion periods
Optionally, build separate models for promotion vs non-promotion scenarios

This helps the model better understand and learn the true effect of promotions on sales.

===============================================================================================================

## B3. Model Evaluation and Deployment

(a) Train-Test Split and Evaluation Metrics

Since the data is time-based (monthly data over three years), the train-test split should follow a temporal approach rather than a random split.

A suitable strategy would be:

Use the first ~2.5 years of data as the training set
Use the most recent 6 months as the test set

This ensures that the model is trained on past data and evaluated on future data, which reflects how it will be used in practice.

A random split is inappropriate because it mixes past and future data. This can lead to data leakage, where the model indirectly learns patterns from future observations, resulting in overly optimistic performance that won’t generalize in real-world use.

For evaluation, the following metrics would be used:

RMSE (Root Mean Squared Error):
Measures the average magnitude of errors, giving more weight to large errors. In this context, it helps identify whether the model is making large mistakes in predicting items sold.
MAE (Mean Absolute Error):
Measures the average absolute difference between predicted and actual values. It is easier to interpret and tells us, on average, how many items the prediction is off by.
R² Score (optional):
Indicates how much variance in items sold is explained by the model. A higher value means better explanatory power.

Together, these metrics provide a balanced understanding of model accuracy and reliability.

--------------------------------------------------------------------------------------

(b) Explaining Model Recommendations Using Feature Importance

If the model recommends different promotions for the same store in different months, this likely reflects changes in underlying features such as seasonality, customer behavior, or external conditions.

Using feature importance, we can identify which factors most influenced the model’s prediction. For example:

In December, features like festival season or higher customer demand may have higher importance, making Loyalty Points Bonus more effective.
In March, factors like lower demand or different customer preferences may favor a Flat Discount.

To investigate this:

Analyze feature importance scores from the model
Compare key features (e.g., month, festival flag, competition density) for the two scenarios
Optionally use local explanation methods (like comparing input feature values)

To communicate this to the marketing team:

Present a simple explanation such as:
“In December, customers respond better to loyalty-based incentives due to festive shopping behavior, while in March, price discounts are more effective due to lower seasonal demand.”

This helps translate model outputs into actionable business insights.

-----------------------------------------------------------------------------------------

(c) Deployment and Monitoring

To deploy the model for monthly recommendations, the following process can be used:

Model Saving:
After training, the model pipeline (including preprocessing and model) can be saved using tools like joblib or pickle.
Data Preparation:
At the start of each month, new data for all 50 stores (including features like store attributes, competition, and calendar information) is collected and prepared in the same format as the training data.
Prediction Pipeline:
The saved model is loaded and used to generate predictions (recommended promotions or expected items sold) for each store.
Automation:
This process can be automated so that recommendations are generated at the beginning of every month without retraining the model.
Monitoring:
To ensure the model remains reliable:
Track prediction errors over time (e.g., RMSE, MAE on recent data)
Monitor changes in input data distribution (data drift)
Compare expected vs actual sales performance after applying recommendations
Retraining Strategy:
If performance degrades significantly or data patterns change, the model should be retrained periodically (e.g., every few months or when drift is detected).

This ensures the model continues to provide accurate and relevant recommendations over time.