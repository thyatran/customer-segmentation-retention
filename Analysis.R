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