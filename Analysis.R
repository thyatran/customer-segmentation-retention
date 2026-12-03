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