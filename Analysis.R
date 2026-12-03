# Project 3: Customer Segmentation and Retention

# 0. Setup ------------------------------------------------

# Load packages
library(completejourney)
library(tidyverse)
library(tidymodels)
library(factoextra)

# Set random seed for reproducibility
set.seed(42)

# Load datasets
data(demographics)
data(transactions_sample)
data(products)

# Inspect datasets
glimpse(demographics)
glimpse(transactions_sample)
glimpse(products)

# 2. Build a customer-level dataset -----------------------

# 2.1 Create a time-based outcome

# Inspect transaction data
nrow(transactions_sample)
n_distinct(transactions_sample$household_id)

# Check transaction date range
min(transactions_sample$transaction_timestamp)
max(transactions_sample$transaction_timestamp)

# Count transactions by month
transactions_sample %>%
  mutate(month = month(transaction_timestamp)) %>%
  count(month)

# Separate observation and holdout periods
observation <- transactions_sample %>%
  filter(month(transaction_timestamp) <= 9)

holdout <- transactions_sample %>%
  filter(month(transaction_timestamp) >= 10)

# Verify the number of rows in each period
nrow(observation)
nrow(holdout)

# Count unique households in each period
n_distinct(observation$household_id)
n_distinct(holdout$household_id)

# Identify households that returned
returned_households <- holdout %>%
  distinct(household_id)

# Create binary retention outcome
retention <- observation %>%
  distinct(household_id) %>%
  mutate(
    retained = if_else(
      household_id %in% returned_households$household_id,
      1L, 0L
    )
  )

# Inspect retention table
head(retention)

# Count retained and non-retained households
table(retention$retained)

# Calculate overall retention rate
mean(retention$retained)


# 2.2 Construct customer features -------------------------

# Define the end of the observation period
observation_end <- as.Date("2017-09-30")

# Construct RFM and purchasing features
customer_features <- observation %>%
  group_by(household_id) %>%
  summarise(
    recency = as.numeric(
      observation_end - max(as_date(transaction_timestamp))
    ),
    frequency = n_distinct(basket_id),
    monetary = sum(sales_value, na.rm = TRUE),
    avg_basket = monetary / frequency,
    product_diversity = n_distinct(product_id),
    .groups = "drop"
  )

# Inspect customer features
head(customer_features)
glimpse(customer_features)
summary(customer_features)

# Join observation transactions with product information
observation_products <- observation %>%
  left_join(
    products %>%
      select(product_id, product_category),
    by = "product_id"
  )

# Calculate number of distinct product categories
category_features <- observation_products %>%
  group_by(household_id) %>%
  summarise(
    category_count = n_distinct(
      product_category, na.rm = TRUE
    ),
    .groups = "drop"
  )

# Add category features to customer-level dataset
customer_features <- customer_features %>%
  left_join(category_features, by = "household_id")

# Inspect results
head(customer_features)
glimpse(customer_features)
summary(customer_features$category_count)

# Verify join did not increase transaction rows
nrow(observation_products)

# Join household demographic information
customer_features <- customer_features %>%
  left_join(
    demographics %>%
      select(household_id, household_size),
    by = "household_id"
  )

# Rename household_size to family_size
customer_features <- customer_features %>%
  rename(family_size = household_size)

# Inspect results
glimpse(customer_features)
summary(customer_features$family_size)

# Count missing family size values
sum(is.na(customer_features$family_size))

# Check family size distribution
table(customer_features$family_size, useNA = "ifany")

# Convert family size to numeric
# Represent households of 5+ people as 5
customer_features <- customer_features %>%
  mutate(
    family_size = as.numeric(
      str_remove(as.character(family_size), "\\+")
    )
  )

# Verify conversion
summary(customer_features$family_size)

# Join retention outcome
customer_data <- customer_features %>%
  left_join(retention, by = "household_id")

# Inspect combined dataset
head(customer_data)
glimpse(customer_data)
summary(customer_data)

# Check missing values in each column
colSums(is.na(customer_data))

# Verify unique households
n_distinct(customer_data$household_id)

# Verify retention distribution
table(customer_data$retained)

# Investigate households with zero spending
customer_data %>%
  filter(monetary == 0)

# Inspect their original transactions
observation %>%
  filter(
    household_id %in%
      customer_data$household_id[customer_data$monetary == 0]
  ) %>%
  select(
    household_id, product_id, quantity,
    sales_value, retail_disc,
    coupon_disc, coupon_match_disc
  )

# Investigate households with zero product categories
customer_data %>%
  filter(category_count == 0)

# Inspect their product category information
observation_products %>%
  filter(
    household_id %in%
      customer_data$household_id[customer_data$category_count == 0]
  ) %>%
  select(household_id, product_id, product_category)

# 3. Principal Component Analysis -------------------------

# Select numerical features for PCA
pca_features <- customer_data %>%
  select(
    recency,
    frequency,
    monetary,
    avg_basket,
    product_diversity,
    category_count
  )

# Inspect selected features
glimpse(pca_features)

# Verify no missing values
colSums(is.na(pca_features))

# Perform PCA with standardized features
pca_result <- prcomp(
  pca_features,
  center = TRUE,
  scale. = TRUE
)

# Inspect PCA results
summary(pca_result)

# Inspect component loadings
pca_result$rotation

# Visualize explained variance
fviz_eig(
  pca_result,
  addlabels = TRUE,
  ylim = c(0, 100)
)

# Visualize principal components and feature relationships
fviz_pca_biplot(
  pca_result,
  axes = c(1, 2),
  geom.ind = "point",
  col.ind = "gray60",
  alpha.ind = 0.3,
  col.var = "steelblue",
  repel = TRUE
)

# Retain the first three principal components
pca_scores <- as_tibble(
  pca_result$x[, 1:3]
)

# Attach household IDs
pca_data <- bind_cols(
  customer_data %>% select(household_id),
  pca_scores
)

# Inspect PCA dataset
head(pca_data)
glimpse(pca_data)

# Verify missing values
colSums(is.na(pca_data))

# 4. K-Means Clustering --------------------------------

# Select principal components for clustering
cluster_features <- pca_data %>%
  select(PC1, PC2, PC3)

# Inspect clustering features
glimpse(cluster_features)

# Verify missing values
colSums(is.na(cluster_features))

# Ensure reproducibility
set.seed(123)

# Determine optimal K using the elbow method
fviz_nbclust(
  cluster_features,
  kmeans,
  method = "wss",
  k.max = 10,
  nstart = 25
) +
  labs(title = "Elbow Method for Optimal K")

# Determine optimal K using the silhouette method
set.seed(123)

fviz_nbclust(
  cluster_features,
  kmeans,
  method = "silhouette",
  k.max = 10,
  nstart = 25
) +
  labs(title = "Silhouette Method for Optimal K")

# Perform K-means clustering with K = 2
set.seed(123)

kmeans_result <- kmeans(
  cluster_features,
  centers = 2,
  nstart = 25
)

# Inspect clustering results
kmeans_result

# Inspect cluster sizes
kmeans_result$size

# Inspect cluster centers
kmeans_result$centers

# Calculate proportion of variance explained by clustering
kmeans_result$betweenss / kmeans_result$totss

# Visualize clusters using original PCA scores
ggplot(
  pca_data %>%
    mutate(cluster = factor(kmeans_result$cluster)),
  aes(x = PC1, y = PC2, color = cluster)
) +
  geom_point(alpha = 0.5, size = 1.5) +
  scale_color_manual(
    values = c("steelblue", "darkorange")
  ) +
  labs(
    title = "K-Means Customer Clusters",
    x = "PC1 (67.73%)",
    y = "PC2 (16.76%)",
    color = "Cluster"
  ) +
  theme_minimal()

# Attach cluster assignments to household IDs
cluster_assignments <- pca_data %>%
  select(household_id) %>%
  mutate(cluster = factor(kmeans_result$cluster))

# Join cluster assignments to customer-level dataset
customer_data <- customer_data %>%
  left_join(cluster_assignments, by = "household_id")

# Inspect updated dataset
head(customer_data)
glimpse(customer_data)

# Verify cluster distribution
table(customer_data$cluster)

# Verify missing cluster assignments
sum(is.na(customer_data$cluster))

# Verify unique households
n_distinct(customer_data$household_id)

# 5. Customer Segmentation ----------------------------

# Calculate customer characteristics by cluster
segment_profiles <- customer_data %>%
  group_by(cluster) %>%
  summarise(
    households = n(),
    avg_recency = mean(recency),
    avg_frequency = mean(frequency),
    avg_monetary = mean(monetary),
    avg_basket_value = mean(avg_basket),
    avg_product_diversity = mean(product_diversity),
    avg_category_count = mean(category_count),
    .groups = "drop"
  )

# Inspect customer segment profiles
print(segment_profiles, width = Inf)

# Create readable segment comparison table
segment_comparison <- segment_profiles %>%
  mutate(
    across(
      starts_with("avg_"),
      ~ round(.x, 2)
    )
  )

# Inspect segment comparison
print(segment_comparison, width = Inf)

# Calculate retention rates by customer segment
segment_retention <- customer_data %>%
  group_by(cluster) %>%
  summarise(
    households = n(),
    retained_households = sum(retained == 1),
    non_retained_households = sum(retained == 0),
    retention_rate = mean(retained) * 100,
    non_retention_rate = (1 - mean(retained)) * 100,
    .groups = "drop"
  )

# Inspect segment retention rates
print(segment_retention, width = Inf)

# Calculate overall retention rate
mean(customer_data$retained) * 100

# Combine segment profiles and retention rates
segment_summary <- segment_profiles %>%
  left_join(
    segment_retention %>%
      select(
        cluster,
        retained_households,
        non_retained_households,
        retention_rate,
        non_retention_rate
      ),
    by = "cluster"
  )

# Inspect complete segment summary
print(segment_summary, width = Inf)

# Customer purchasing behavior comparison
# Reshape segment profiles for visualization
segment_plot_data <- segment_profiles %>%
  select(-households) %>%
  pivot_longer(
    cols = starts_with("avg_"),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric = recode(
      metric,
      avg_recency = "Recency (Days)",
      avg_frequency = "Shopping Frequency",
      avg_monetary = "Monetary Value ($)",
      avg_basket_value = "Average Basket Value ($)",
      avg_product_diversity = "Product Diversity",
      avg_category_count = "Category Count"
    )
  )

# Visualize purchasing behavior by segment
ggplot(
  segment_plot_data,
  aes(x = cluster, y = value, fill = cluster)
) +
  geom_col(width = 0.6) +
  geom_text(
    aes(label = round(value, 2)),
    vjust = -0.5,
    size = 3.5
  ) +
  facet_wrap(~ metric, scales = "free_y", ncol = 3) +
  scale_fill_manual(
    values = c("steelblue", "darkorange")
  ) +
  scale_y_continuous(
    expand = expansion(mult = c(0, 0.15))
  ) +
  labs(
    title = "Customer Purchasing Behavior by Segment",
    x = "Cluster",
    y = "Average Value",
    fill = "Cluster"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

# Retention rate comparison
# Visualize retention rates by segment
ggplot(
  segment_retention,
  aes(x = cluster, y = retention_rate, fill = cluster)
) +
  geom_col(width = 0.6) +
  geom_text(
    aes(label = paste0(round(retention_rate, 2), "%")),
    vjust = -0.5
  ) +
  geom_hline(
    yintercept = mean(customer_data$retained) * 100,
    linetype = "dashed",
    color = "gray40"
  ) +
  scale_fill_manual(
    values = c("steelblue", "darkorange")
  ) +
  scale_y_continuous(
    limits = c(0, 110),
    breaks = seq(0, 100, 20)
  ) +
  labs(
    title = "Customer Retention Rate by Segment",
    subtitle = "Dashed line represents overall retention rate",
    x = "Cluster",
    y = "Retention Rate (%)"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

# Assign meaningful customer segment names
customer_data <- customer_data %>%
  mutate(
    segment = case_when(
      cluster == "1" ~ "Low-Engagement Customers",
      cluster == "2" ~ "High-Value Customers"
    )
  )

# Add segment names to summary table
segment_summary <- segment_summary %>%
  mutate(
    segment = case_when(
      cluster == "1" ~ "Low-Engagement Customers",
      cluster == "2" ~ "High-Value Customers"
    )
  ) %>%
  relocate(segment, .after = cluster)

# Inspect named customer segments
print(segment_summary, width = Inf)

# Verify segment distribution
table(customer_data$segment)

# Verify missing segment assignments
sum(is.na(customer_data$segment))

# Calculate spending contribution by segment
segment_value <- customer_data %>%
  group_by(cluster, segment) %>%
  summarise(
    households = n(),
    total_spending = sum(monetary),
    avg_spending = mean(monetary),
    .groups = "drop"
  ) %>%
  mutate(
    household_share = households / sum(households) * 100,
    spending_share = total_spending / sum(total_spending) * 100
  )

# Inspect segment spending contribution
print(segment_value, width = Inf)

# 6. Logistic Regression ----------------------------------

# Prepare customer retention modeling dataset
model_data <- customer_data %>%
  select(
    household_id,
    retained,
    recency,
    frequency,
    monetary,
    avg_basket,
    product_diversity,
    category_count,
    cluster,
    segment
  )

# Inspect modeling dataset
glimpse(model_data)

# Verify dataset dimensions
dim(model_data)

# Check missing values
colSums(is.na(model_data))

# Inspect target variable distribution
table(model_data$retained)

# Calculate target variable proportions
prop.table(table(model_data$retained)) * 100

# Create stratified training and testing sets
set.seed(123)

train_data <- model_data %>%
  group_by(retained) %>%
  slice_sample(prop = 0.8) %>%
  ungroup()

test_data <- model_data %>%
  anti_join(train_data, by = "household_id")

# Inspect dataset dimensions
dim(train_data)
dim(test_data)

# Verify training target distribution
table(train_data$retained)
prop.table(table(train_data$retained)) * 100

# Verify testing target distribution
table(test_data$retained)
prop.table(table(test_data$retained)) * 100

# Verify no overlapping households
length(intersect(
  train_data$household_id,
  test_data$household_id
))

# Verify all households are accounted for
nrow(train_data) + nrow(test_data)

# Fit logistic regression model
logistic_model <- glm(
  retained ~ recency +
    frequency +
    monetary +
    avg_basket +
    product_diversity +
    category_count,
  data = train_data,
  family = binomial(link = "logit")
)

# Inspect model summary
summary(logistic_model)

# Verify model convergence
logistic_model$converged

# Calculate Akaike Information Criterion
AIC(logistic_model)

# Calculate McFadden's pseudo R-squared
1 - (
  logistic_model$deviance /
    logistic_model$null.deviance
)

# install.packages("car")
library(car)

# Check multicollinearity using Variance Inflation Factor
vif_values <- car::vif(logistic_model)

# Inspect VIF values
print(vif_values)

# Create VIF summary table
vif_summary <- tibble(
  feature = names(vif_values),
  vif = as.numeric(vif_values)
) %>%
  arrange(desc(vif))

# Inspect VIF summary
print(vif_summary)

# Examine predictor correlations using training data
predictor_correlations <- train_data %>%
  select(
    recency,
    frequency,
    monetary,
    avg_basket,
    product_diversity,
    category_count
  ) %>%
  cor()

# Inspect correlation matrix
round(predictor_correlations, 2)

# Fit reduced logistic regression model using RFM features
logistic_model_reduced <- glm(
  retained ~ recency +
    frequency +
    monetary,
  data = train_data,
  family = binomial(link = "logit")
)

# Inspect reduced model summary
summary(logistic_model_reduced)

# Verify model convergence
logistic_model_reduced$converged

# Check multicollinearity in reduced model
car::vif(logistic_model_reduced)

# Compare full and reduced models
model_comparison <- tibble(
  model = c("Full Model", "Reduced RFM Model"),
  predictors = c(6, 3),
  aic = c(
    AIC(logistic_model),
    AIC(logistic_model_reduced)
  ),
  pseudo_r2 = c(
    1 - logistic_model$deviance /
      logistic_model$null.deviance,
    1 - logistic_model_reduced$deviance /
      logistic_model_reduced$null.deviance
  )
)

# Inspect model comparison
print(model_comparison)

# Perform likelihood ratio test
anova(
  logistic_model_reduced,
  logistic_model,
  test = "Chisq"
)

# Generate retention probability predictions
test_predictions <- test_data %>%
  mutate(
    prob_full = predict(
      logistic_model,
      newdata = test_data,
      type = "response"
    ),
    prob_reduced = predict(
      logistic_model_reduced,
      newdata = test_data,
      type = "response"
    )
  )

# Convert probabilities into predicted classes
test_predictions <- test_predictions %>%
  mutate(
    pred_full = if_else(prob_full >= 0.5, 1L, 0L),
    pred_reduced = if_else(prob_reduced >= 0.5, 1L, 0L)
  )

# Inspect predictions
test_predictions %>%
  select(
    household_id,
    retained,
    prob_full,
    prob_reduced,
    pred_full,
    pred_reduced
  ) %>%
  head(10)

# Summarize predicted probabilities
summary(test_predictions$prob_full)
summary(test_predictions$prob_reduced)

# Check missing predictions
sum(is.na(test_predictions$prob_full))
sum(is.na(test_predictions$prob_reduced))

# Inspect predicted class distributions
table(test_predictions$pred_full)
table(test_predictions$pred_reduced)

# Calculate majority-class baseline accuracy
mean(test_data$retained == 1)

#install.packages("pROC")
library(pROC)

# Create confusion matrices
confusion_full <- table(
  Actual = test_predictions$retained,
  Predicted = test_predictions$pred_full
)

confusion_reduced <- table(
  Actual = test_predictions$retained,
  Predicted = test_predictions$pred_reduced
)

# Inspect confusion matrices
print(confusion_full)
print(confusion_reduced)

# Define model evaluation function
# Non-retention (0) is treated as the positive class
evaluate_model <- function(actual, predicted, probability) {
  
  tp <- sum(actual == 0 & predicted == 0)
  tn <- sum(actual == 1 & predicted == 1)
  fp <- sum(actual == 1 & predicted == 0)
  fn <- sum(actual == 0 & predicted == 1)
  
  accuracy <- (tp + tn) / length(actual)
  precision <- tp / (tp + fp)
  recall <- tp / (tp + fn)
  specificity <- tn / (tn + fp)
  f1 <- 2 * precision * recall / (precision + recall)
  
  roc_result <- pROC::roc(
    response = actual,
    predictor = probability,
    levels = c(0, 1),
    direction = "<",
    quiet = TRUE
  )
  
  tibble(
    accuracy = accuracy,
    precision = precision,
    recall = recall,
    specificity = specificity,
    f1_score = f1,
    balanced_accuracy = (recall + specificity) / 2,
    auc = as.numeric(pROC::auc(roc_result))
  )
}

# Evaluate full model
performance_full <- evaluate_model(
  test_predictions$retained,
  test_predictions$pred_full,
  test_predictions$prob_full
)

# Evaluate reduced RFM model
performance_reduced <- evaluate_model(
  test_predictions$retained,
  test_predictions$pred_reduced,
  test_predictions$prob_reduced
)

# Combine model performance results
performance_comparison <- bind_rows(
  performance_full %>%
    mutate(model = "Full Model"),
  performance_reduced %>%
    mutate(model = "Reduced RFM Model")
) %>%
  select(model, everything())

# Inspect model performance
print(performance_comparison, width = Inf)

# Generate ROC curves
roc_full <- pROC::roc(
  response = test_predictions$retained,
  predictor = test_predictions$prob_full,
  levels = c(0, 1),
  direction = "<",
  quiet = TRUE
)

roc_reduced <- pROC::roc(
  response = test_predictions$retained,
  predictor = test_predictions$prob_reduced,
  levels = c(0, 1),
  direction = "<",
  quiet = TRUE
)

# Create ROC curve plotting dataset
roc_plot_data <- bind_rows(
  tibble(
    false_positive_rate = 1 - roc_full$specificities,
    true_positive_rate = roc_full$sensitivities,
    model = "Full Model"
  ),
  tibble(
    false_positive_rate = 1 - roc_reduced$specificities,
    true_positive_rate = roc_reduced$sensitivities,
    model = "Reduced RFM Model"
  )
)

# Visualize ROC curves
ggplot(
  roc_plot_data,
  aes(
    x = false_positive_rate,
    y = true_positive_rate,
    color = model
  )
) +
  geom_path(linewidth = 1) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    color = "gray50"
  ) +
  scale_color_manual(
    values = c(
      "Full Model" = "steelblue",
      "Reduced RFM Model" = "darkorange"
    )
  ) +
  coord_equal() +
  labs(
    title = "ROC Curve Comparison",
    subtitle = "Full Model AUC = 0.846 | Reduced RFM AUC = 0.841",
    x = "False Positive Rate",
    y = "True Positive Rate",
    color = "Model"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

# Create stratified training and validation sets
set.seed(123)

threshold_train <- train_data %>%
  group_by(retained) %>%
  slice_sample(prop = 0.8) %>%
  ungroup()

validation_data <- train_data %>%
  anti_join(threshold_train, by = "household_id")

# Inspect dataset dimensions
dim(threshold_train)
dim(validation_data)

# Verify target distributions
table(threshold_train$retained)
table(validation_data$retained)

prop.table(table(threshold_train$retained)) * 100
prop.table(table(validation_data$retained)) * 100

# Verify no overlapping households
length(intersect(
  threshold_train$household_id,
  validation_data$household_id
))

# Fit reduced RFM model for threshold optimization
threshold_model <- glm(
  retained ~ recency + frequency + monetary,
  data = threshold_train,
  family = binomial(link = "logit")
)

# Generate validation probabilities
validation_data <- validation_data %>%
  mutate(
    retention_probability = predict(
      threshold_model,
      newdata = validation_data,
      type = "response"
    )
  )

# Inspect validation probabilities
summary(validation_data$retention_probability)

# Verify no missing predictions
sum(is.na(validation_data$retention_probability))

# Define candidate classification thresholds
thresholds <- seq(0.30, 0.95, by = 0.01)

# Evaluate classification performance at each threshold
threshold_results <- bind_rows(
  lapply(thresholds, function(threshold) {
    
    predicted <- ifelse(
      validation_data$retention_probability >= threshold,
      1,
      0
    )
    
    evaluate_model(
      validation_data$retained,
      predicted,
      validation_data$retention_probability
    ) %>%
      mutate(
        threshold = threshold,
        predicted_at_risk = sum(predicted == 0)
      )
  })
) %>%
  select(threshold, predicted_at_risk, everything())

# Inspect threshold evaluation results
print(threshold_results, n = Inf, width = Inf)

# Compare selected classification thresholds
threshold_results %>%
  filter(
    round(threshold, 2) %in%
      c(0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90)
  ) %>%
  print(width = Inf)

# Identify the top 10 thresholds by F1-score
threshold_results %>%
  arrange(desc(f1_score), desc(recall)) %>%
  head(10) %>%
  print(width = Inf)

# Select the optimal threshold based on F1-score
optimal_threshold <- threshold_results %>%
  filter(is.finite(f1_score)) %>%
  arrange(desc(f1_score), desc(recall)) %>%
  slice(1)

# Inspect selected threshold
print(optimal_threshold, width = Inf)

# Store selected threshold value
best_threshold <- optimal_threshold$threshold

best_threshold

# Prepare threshold performance data for visualization
threshold_plot_data <- threshold_results %>%
  select(
    threshold,
    precision,
    recall,
    f1_score,
    balanced_accuracy
  ) %>%
  pivot_longer(
    cols = -threshold,
    names_to = "metric",
    values_to = "score"
  ) %>%
  mutate(
    metric = dplyr::recode(
      metric,
      precision = "Precision",
      recall = "Recall",
      f1_score = "F1-score",
      balanced_accuracy = "Balanced Accuracy"
    )
  )

# Visualize classification threshold performance
ggplot(
  threshold_plot_data,
  aes(
    x = threshold,
    y = score,
    color = metric
  )
) +
  geom_line(linewidth = 1) +
  geom_vline(
    xintercept = 0.50,
    linetype = "dashed",
    color = "gray50"
  ) +
  geom_vline(
    xintercept = best_threshold,
    linetype = "dashed",
    color = "black"
  ) +
  geom_point(
    data = optimal_threshold,
    aes(
      x = threshold,
      y = f1_score
    ),
    inherit.aes = FALSE,
    color = "darkorange",
    size = 3
  ) +
  scale_color_manual(
    values = c(
      "Precision" = "steelblue",
      "Recall" = "forestgreen",
      "F1-score" = "darkorange",
      "Balanced Accuracy" = "mediumpurple"
    )
  ) +
  scale_x_continuous(
    breaks = sort(unique(c(
      seq(0.30, 0.90, by = 0.10),
      best_threshold
    )))
  ) +
  scale_y_continuous(
    limits = c(0, 1),
    labels = scales::label_percent()
  ) +
  labs(
    title = "Classification Threshold Performance",
    subtitle = paste(
      "Default threshold = 0.50 |",
      "Selected threshold =", best_threshold
    ),
    x = "Retention Probability Threshold",
    y = "Performance Score",
    color = "Metric"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

# Visualize number of households classified as at risk
ggplot(
  threshold_results,
  aes(
    x = threshold,
    y = predicted_at_risk
  )
) +
  geom_line(
    color = "steelblue",
    linewidth = 1
  ) +
  geom_vline(
    xintercept = 0.50,
    linetype = "dashed",
    color = "gray50"
  ) +
  geom_vline(
    xintercept = best_threshold,
    linetype = "dashed",
    color = "black"
  ) +
  geom_point(
    data = optimal_threshold,
    color = "darkorange",
    size = 3
  ) +
  geom_text(
    data = optimal_threshold,
    aes(
      label = paste(
        predicted_at_risk,
        "households"
      )
    ),
    vjust = -1,
    color = "darkorange"
  ) +
  labs(
    title = "At-Risk Household Targeting by Threshold",
    subtitle = paste(
      "Selected retention threshold =", best_threshold
    ),
    x = "Retention Probability Threshold",
    y = "Number of At-Risk Households"
  ) +
  theme_minimal()

# Apply optimized threshold to testing predictions
test_predictions <- test_predictions %>%
  mutate(
    pred_optimized = if_else(
      prob_reduced >= best_threshold,
      1L,
      0L
    )
  )

# Inspect optimized predictions
test_predictions %>%
  select(
    household_id,
    retained,
    prob_reduced,
    pred_reduced,
    pred_optimized
  ) %>%
  head(10)

# Inspect optimized predicted class distribution
table(test_predictions$pred_optimized)

# Create confusion matrix for optimized threshold
confusion_optimized <- table(
  Actual = test_predictions$retained,
  Predicted = test_predictions$pred_optimized
)

# Compare confusion matrices
print(confusion_reduced)
print(confusion_optimized)

# Evaluate reduced RFM model at optimized threshold
performance_optimized <- evaluate_model(
  test_predictions$retained,
  test_predictions$pred_optimized,
  test_predictions$prob_reduced
)

# Inspect optimized performance
print(performance_optimized, width = Inf)

# Compare reduced RFM model across thresholds
final_threshold_comparison <- bind_rows(
  performance_reduced %>%
    mutate(
      model = "Default Threshold",
      threshold = 0.50
    ),
  performance_optimized %>%
    mutate(
      model = "Optimized Threshold",
      threshold = best_threshold
    )
) %>%
  select(model, threshold, everything())

# Inspect final threshold comparison
print(final_threshold_comparison, width = Inf)

# Calculate changes in model performance
threshold_improvement <- tibble(
  metric = c(
    "Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1-score",
    "Balanced Accuracy",
    "ROC-AUC"
  ),
  default = c(
    performance_reduced$accuracy,
    performance_reduced$precision,
    performance_reduced$recall,
    performance_reduced$specificity,
    performance_reduced$f1_score,
    performance_reduced$balanced_accuracy,
    performance_reduced$auc
  ),
  optimized = c(
    performance_optimized$accuracy,
    performance_optimized$precision,
    performance_optimized$recall,
    performance_optimized$specificity,
    performance_optimized$f1_score,
    performance_optimized$balanced_accuracy,
    performance_optimized$auc
  )
) %>%
  mutate(
    change = optimized - default
  )

# Inspect performance improvements
print(threshold_improvement, n = Inf)

# 6.10 Odds Ratio Interpretation

# Inspect final reduced RFM model
summary(logistic_model_reduced)

# Extract model coefficients and odds ratios
odds_ratio_table <- broom::tidy(
  logistic_model_reduced,
  conf.int = TRUE
) %>%
  mutate(
    odds_ratio = exp(estimate),
    odds_ratio_lower = exp(conf.low),
    odds_ratio_upper = exp(conf.high)
  ) %>%
  select(
    term,
    estimate,
    std.error,
    statistic,
    p.value,
    odds_ratio,
    odds_ratio_lower,
    odds_ratio_upper
  )

# Inspect odds ratio results
print(odds_ratio_table, width = Inf)

# 6.10.2 Calculate interpretable odds ratios

scaled_odds_ratios <- odds_ratio_table %>%
  filter(term != "(Intercept)") %>%
  mutate(
    increment = case_when(
      term == "recency" ~ 30,
      term == "frequency" ~ 5,
      term == "monetary" ~ 100
    ),
    scaled_odds_ratio = exp(estimate * increment),
    scaled_lower = odds_ratio_lower^increment,
    scaled_upper = odds_ratio_upper^increment,
    percent_change = (scaled_odds_ratio - 1) * 100,
    significance = if_else(
      p.value < 0.05,
      "Significant",
      "Not Significant"
    )
  ) %>%
  select(
    term,
    increment,
    scaled_odds_ratio,
    scaled_lower,
    scaled_upper,
    percent_change,
    p.value,
    significance
  )

# Inspect interpretable odds ratios
print(scaled_odds_ratios, width = Inf)

# 6.10.3 Visualize scaled odds ratios

# Prepare odds ratio visualization data
odds_ratio_plot_data <- scaled_odds_ratios %>%
  mutate(
    predictor = case_when(
      term == "recency" ~ "Recency (+30 units)",
      term == "frequency" ~ "Frequency (+5 units)",
      term == "monetary" ~ "Monetary (+100 units)"
    ),
    predictor = factor(
      predictor,
      levels = c(
        "Monetary (+100 units)",
        "Frequency (+5 units)",
        "Recency (+30 units)"
      )
    )
  )

# Create odds ratio forest plot
ggplot(
  odds_ratio_plot_data,
  aes(
    x = scaled_odds_ratio,
    y = predictor,
    color = significance
  )
) +
  geom_vline(
    xintercept = 1,
    linetype = "dashed",
    color = "gray50"
  ) +
  geom_errorbar(
    aes(
      xmin = scaled_lower,
      xmax = scaled_upper
    ),
    orientation = "y",
    width = 0.15,
    linewidth = 0.8
  ) +
  geom_point(size = 3.5) +
  geom_text(
    aes(label = sprintf("%.3f", scaled_odds_ratio)),
    nudge_y = 0.2,
    show.legend = FALSE,
    size = 3.5
  ) +
  scale_x_log10(
    breaks = c(0.5, 1, 2, 4)
  ) +
  scale_color_manual(
    values = c(
      "Significant" = "steelblue",
      "Not Significant" = "gray60"
    )
  ) +
  labs(
    title = "Purchasing Behavior and Retention Odds",
    subtitle = "Scaled odds ratios with 95% confidence intervals",
    x = "Odds Ratio (Log Scale)",
    y = NULL,
    color = "Statistical Significance"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

# 6.11 Customer-Level Retention and Risk Scoring

# 6.11.1 Generate household-level risk scores

household_risk_scores <- model_data %>%
  mutate(
    retention_probability = predict(
      logistic_model_reduced,
      newdata = model_data,
      type = "response"
    ),
    non_retention_probability = 1 - retention_probability,
    predicted_retention = if_else(
      retention_probability >= best_threshold,
      1L,
      0L
    ),
    risk_status = if_else(
      predicted_retention == 0,
      "At Risk",
      "Likely Retained"
    )
  )

# Inspect household-level predictions
household_risk_scores %>%
  select(
    household_id,
    recency,
    frequency,
    monetary,
    retention_probability,
    non_retention_probability,
    risk_status
  ) %>%
  head(10)

# Inspect dataset dimensions
dim(household_risk_scores)

# Inspect probability distributions
summary(household_risk_scores$retention_probability)
summary(household_risk_scores$non_retention_probability)

# Inspect predicted risk distribution
table(household_risk_scores$risk_status)

# Inspect predicted risk percentages
prop.table(table(household_risk_scores$risk_status)) * 100

# Verify no missing predictions
sum(is.na(household_risk_scores$retention_probability))

# 6.11.2 Create customer risk tiers

household_risk_scores <- household_risk_scores %>%
  mutate(
    risk_tier = case_when(
      retention_probability < 0.50 ~ "High Risk",
      retention_probability < best_threshold ~ "Moderate Risk",
      retention_probability < 0.90 ~ "Low Risk",
      TRUE ~ "Very Low Risk"
    ),
    risk_tier = factor(
      risk_tier,
      levels = c(
        "High Risk",
        "Moderate Risk",
        "Low Risk",
        "Very Low Risk"
      ),
      ordered = TRUE
    )
  )

# Inspect risk tier distribution
table(household_risk_scores$risk_tier)

# Inspect risk tier percentages
prop.table(table(household_risk_scores$risk_tier)) * 100

# Summarize household characteristics by risk tier
risk_tier_summary <- household_risk_scores %>%
  group_by(risk_tier) %>%
  summarise(
    households = n(),
    avg_recency = mean(recency),
    avg_frequency = mean(frequency),
    avg_monetary = mean(monetary),
    avg_retention_probability = mean(retention_probability),
    avg_non_retention_probability = mean(non_retention_probability),
    .groups = "drop"
  ) %>%
  mutate(
    household_percentage = households / sum(households) * 100
  )

# Inspect risk tier summary
print(risk_tier_summary, width = Inf)

# Verify consistency with binary risk classification
table(
  household_risk_scores$risk_tier,
  household_risk_scores$risk_status
)

# Verify no missing risk tiers
sum(is.na(household_risk_scores$risk_tier))

# 6.11.3 Analyze risk across customer segments

# 6.11.3.1 Verify segment information

# Inspect available household-level variables
names(household_risk_scores)

# Inspect customer segment profiles
print(segment_profiles, width = Inf)

# Inspect customer segment summary
print(segment_summary, width = Inf)

# Inspect PCA data variables
names(pca_data)

# Inspect PCA scores variables
names(pca_scores)

# Verify unique household identifiers
n_distinct(household_risk_scores$household_id)

# 6.11.3.2 Summarize predicted risk by customer segment

segment_risk_summary <- household_risk_scores %>%
  group_by(segment) %>%
  summarise(
    households = n(),
    at_risk_households = sum(risk_status == "At Risk"),
    likely_retained_households = sum(
      risk_status == "Likely Retained"
    ),
    predicted_at_risk_rate = mean(
      risk_status == "At Risk"
    ) * 100,
    avg_retention_probability = mean(
      retention_probability
    ),
    avg_non_retention_probability = mean(
      non_retention_probability
    ),
    actual_non_retained = sum(retained == 0),
    actual_non_retention_rate = mean(retained == 0) * 100,
    .groups = "drop"
  ) %>%
  arrange(desc(predicted_at_risk_rate))

# Inspect segment-level risk summary
print(segment_risk_summary, width = Inf)

# Verify total household counts
sum(segment_risk_summary$households)

# Verify total predicted at-risk households
sum(segment_risk_summary$at_risk_households)

# 6.11.3.3 Analyze risk tier distribution by segment

segment_risk_tiers <- household_risk_scores %>%
  count(segment, risk_tier, name = "households") %>%
  complete(
    segment,
    risk_tier,
    fill = list(households = 0)
  ) %>%
  group_by(segment) %>%
  mutate(
    percentage = households / sum(households) * 100
  ) %>%
  ungroup()

# Inspect risk tier distribution by segment
print(segment_risk_tiers, n = Inf, width = Inf)

# Create cross-tabulation of segments and risk tiers
table(
  household_risk_scores$segment,
  household_risk_scores$risk_tier
)

# Inspect within-segment risk tier percentages
prop.table(
  table(
    household_risk_scores$segment,
    household_risk_scores$risk_tier
  ),
  margin = 1
) * 100

# 6.11.4 Identify high-priority households

# 6.11.4.1 Create ranked at-risk household list

at_risk_households <- household_risk_scores %>%
  filter(risk_status == "At Risk") %>%
  arrange(desc(non_retention_probability), household_id) %>%
  mutate(
    risk_rank = row_number()
  ) %>%
  select(
    risk_rank,
    household_id,
    segment,
    risk_tier,
    recency,
    frequency,
    monetary,
    retention_probability,
    non_retention_probability
  )

# Inspect top 20 at-risk households
print(
  head(at_risk_households, 20),
  width = Inf
)

# Verify number of at-risk households
nrow(at_risk_households)

# Inspect risk tier distribution
table(at_risk_households$risk_tier)

# Inspect non-retention probability distribution
summary(at_risk_households$non_retention_probability)

# 6.11.4.2 Identify immediate intervention households

high_priority_households <- at_risk_households %>%
  filter(risk_tier == "High Risk")

# Inspect top 10 high-priority households
print(
  head(high_priority_households, 10),
  width = Inf
)

# Verify number of high-priority households
nrow(high_priority_households)

# Summarize high-priority household characteristics
high_priority_summary <- high_priority_households %>%
  summarise(
    households = n(),
    avg_recency = mean(recency),
    avg_frequency = mean(frequency),
    avg_monetary = mean(monetary),
    avg_retention_probability = mean(
      retention_probability
    ),
    avg_non_retention_probability = mean(
      non_retention_probability
    ),
    total_historical_spending = sum(monetary)
  )

print(high_priority_summary, width = Inf)

# 6.11.5 Visualize customer risk distribution

# 6.11.5.1 Overall customer risk tier distribution

ggplot(
  risk_tier_summary,
  aes(
    x = risk_tier,
    y = households,
    fill = risk_tier
  )
) +
  geom_col(width = 0.65) +
  geom_text(
    aes(
      label = paste0(
        scales::comma(households),
        "\n(",
        round(household_percentage, 1),
        "%)"
      )
    ),
    vjust = -0.5,
    size = 3.8
  ) +
  scale_fill_manual(
    values = c(
      "High Risk" = "#C44E52",
      "Moderate Risk" = "#E69F00",
      "Low Risk" = "#4C78A8",
      "Very Low Risk" = "#59A14F"
    )
  ) +
  scale_y_continuous(
    labels = scales::comma,
    expand = expansion(mult = c(0, 0.15))
  ) +
  labs(
    title = "Customer Risk Tier Distribution",
    subtitle = "Predicted retention risk across 2,328 households",
    x = "Risk Tier",
    y = "Number of Households"
  ) +
  theme_minimal() +
  theme(
    legend.position = "none",
    panel.grid.major.x = element_blank(),
    panel.grid.minor = element_blank()
  )

# 6.11.5.2 Risk tier distribution across customer segments

ggplot(
  segment_risk_tiers,
  aes(
    x = segment,
    y = percentage,
    fill = risk_tier
  )
) +
  geom_col(width = 0.6) +
  geom_text(
    aes(
      label = if_else(
        percentage >= 5,
        paste0(round(percentage, 1), "%"),
        ""
      )
    ),
    position = position_stack(vjust = 0.5),
    color = "white",
    size = 3.8
  ) +
  scale_fill_manual(
    values = c(
      "High Risk" = "#C44E52",
      "Moderate Risk" = "#E69F00",
      "Low Risk" = "#4C78A8",
      "Very Low Risk" = "#59A14F"
    )
  ) +
  scale_y_continuous(
    labels = scales::label_percent(scale = 1),
    breaks = seq(0, 100, 25),
    expand = expansion(mult = c(0, 0.02))
  ) +
  labs(
    title = "Retention Risk Across Customer Segments",
    subtitle = "Within-segment distribution of predicted risk tiers",
    x = "Customer Segment",
    y = "Percentage of Households",
    fill = "Risk Tier"
  ) +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    panel.grid.major.x = element_blank(),
    panel.grid.minor = element_blank()
  )

# 6.11.5.3 Non-retention probability distribution

ggplot(
  household_risk_scores,
  aes(
    x = non_retention_probability,
    fill = risk_tier
  )
) +
  geom_histogram(
    binwidth = 0.02,
    boundary = 0,
    color = "white",
    linewidth = 0.2
  ) +
  geom_vline(
    xintercept = 1 - best_threshold,
    linetype = "dashed",
    color = "black",
    linewidth = 0.8
  ) +
  geom_vline(
    xintercept = 0.50,
    linetype = "dashed",
    color = "#C44E52",
    linewidth = 0.8
  ) +
  scale_fill_manual(
    values = c(
      "High Risk" = "#C44E52",
      "Moderate Risk" = "#E69F00",
      "Low Risk" = "#4C78A8",
      "Very Low Risk" = "#59A14F"
    )
  ) +
  scale_x_continuous(
    labels = scales::label_percent(),
    breaks = seq(0, 0.7, 0.1)
  ) +
  scale_y_continuous(
    labels = scales::comma
  ) +
  labs(
    title = "Distribution of Non-Retention Probabilities",
    subtitle = "Dashed lines indicate at-risk and high-risk thresholds",
    x = "Predicted Non-Retention Probability",
    y = "Number of Households",
    fill = "Risk Tier"
  ) +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank()
  )