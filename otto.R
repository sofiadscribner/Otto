# load necessary packages

library(tidymodels)
library(tidyverse)
library(vroom)

# read in data

train <- read_csv('train.csv')%>%
  mutate(target = as.factor(target))

test <- read_csv('test.csv')


# create recipe

recipe <- recipe(target ~., data = train) %>%
  update_role(id, new_role = "ID") %>% # making sure not to use id as a predictor
  step_zv(all_predictors()) # remove zero-variance columns

# MODEL 1: RANDOM FOREST

# create model


rf_model <- rand_forest(
  mtry = 5,
  trees = 1000,
  min_n = 10
) %>%
  set_engine("ranger", importance = "impurity") %>%
  set_mode("classification")

# workflow

rf_workflow <- workflow() %>%
  add_model(rf_model) %>%
  add_recipe(rf_recipe) %>%
  fit(data = train)

# make preds

forest_preds <- predict(rf_workflow,
                        new_data = test,
                        type = "prob")

# format for kaggle submission

names(forest_preds) <- levels(train$target)

forest_sub <- bind_cols(
  test %>% select(id),
  forest_preds
)


# save predictions locally

vroom_write(x=forest_sub, file="./ForestPreds.csv", delim=",")

# MODEL 2: XGBOOST

# model

xgb_model <- boost_tree(
  trees = 500,
  tree_depth = 6,
  learn_rate = 0.1,
  min_n = 3,
  loss_reduction = 0,
  sample_size = 0.8,
  mtry = ncol(train) - 1
) %>%
  set_mode("classification") %>%
  set_engine("xgboost", nthread = parallel::detectCores())

# workflow

xgb_workflow <- workflow() %>%
  add_recipe(recipe) %>%
  add_model(xgb_model)

# fit model

xgb_fit <- xgb_workflow %>% fit(data = train)

# make preds

xgb_preds <- predict(xgb_fit, test, type = "prob")

# Rename columns to match Kaggle expectations
names(xgb_preds) <- levels(train$target)

# Combine with id
submission <- bind_cols(
  test %>% select(id),
  xgb_preds
)

# Save
vroom_write(submission, "./XGBoostPreds.csv", delim = ",")


# MODEL 3 : MULTINOMIAL LOGISTIC REGRESSION

# updated recipe

log_recipe <- recipe(target ~ ., data = train) %>%
  step_zv(all_predictors()) %>%    # remove zero-variance predictors
  step_normalize(all_predictors()) # scale features

# model

log_spec <- multinom_reg(
  penalty = 0.01,   # L2 regularization (Ridge); you can tune this
  mixture = 0        # 0 = Ridge, 1 = Lasso
) %>%
  set_engine("glmnet") %>%
  set_mode("classification")


# workflow

log_workflow <- workflow() %>%
  add_recipe(log_recipe) %>%
  add_model(log_spec)


# fit training data

log_fit <- log_workflow %>% fit(data = train)


# make preds

log_preds <- predict(log_fit, test, type = "prob")


# Rename columns to match Kaggle
names(log_preds) <- levels(train$target)

# Combine with id
submission <- bind_cols(
  test %>% select(id),
  log_preds
)

# Save CSV
vroom::vroom_write(submission, "./Logistic_Submission.csv", delim = ",")
