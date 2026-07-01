# Install required packages if missing:
# install.packages(c("readxl", "dplyr", "tidyr", "boot"))

library(readxl)
library(dplyr)
library(tidyr)
library(boot)

# ---------------------------------------------------------
# 1. Setup and Data Loading
# ---------------------------------------------------------
set.seed(42)

file_path <- "C:/Users/tanay/OneDrive/Desktop/Huang/Asymmetry Project/All Data/Asymmetry All DataFrame.xlsx"
df <- read_excel(file_path, sheet = "Sheet1")

# Remove invalid BabyIDs
df <- df %>% filter(!grepl("_", BabyID))

METRICS <- c("FA", "MD", "RD", "AD")
TRACTS <- c("SLF", "EC", "IFO", "UNC", "CC", "TAP")
N_BOOTSTRAPS <- 1000
TARGET_POWER <- 0.95
ALPHA <- 0.05

# Define your fixed unbalanced group proportions 
group_weights <- c(17/84, 35/81, 32/81)

# ---------------------------------------------------------
# 2. Mathematical Functions
# ---------------------------------------------------------

# Function to calculate weighted Cohen's f for unbalanced designs
calc_weighted_f <- function(data, indices) {
  d <- data[indices, ]
  
  group_stats <- d %>%
    group_by(Template) %>%
    summarise(
      n = n(),
      mean = mean(Value, na.rm = TRUE),
      var = var(Value, na.rm = TRUE),
      .groups = "drop"
    )
  
  N_total <- sum(group_stats$n)
  k <- nrow(group_stats)
  
  # Skip invalid bootstrap samples
  if(k < 2 || any(group_stats$var == 0, na.rm = TRUE)) return(NA)
  
  # Calculate weighted components
  weights <- group_stats$n / N_total
  grand_mean <- sum(weights * group_stats$mean)
  
  var_between <- sum(weights * (group_stats$mean - grand_mean)^2)
  var_within <- sum((group_stats$n - 1) * group_stats$var) / (N_total - k)
  
  # Protect against division by zero or negative variances
  if (var_within <= 0 || var_between <= 0) return(NA)
  
  return(sqrt(var_between / var_within))
}

# Function to solve for exact total N using non-centrality parameter (lambda)
solve_unbalanced_power <- function(f_val, k_groups) {
  if(is.na(f_val) || f_val <= 0) return(NA)
  
  power_func <- function(N) {
    lambda <- (f_val^2) * N
    df1 <- k_groups - 1
    df2 <- N - k_groups
    crit_F <- qf(1 - ALPHA, df1, df2)
    current_power <- 1 - pf(crit_F, df1, df2, lambda)
    return(current_power - TARGET_POWER)
  }
  
  # Use root finding to determine required N
  tryCatch({
    res <- uniroot(power_func, lower = k_groups + 1, upper = 10000)
    return(ceiling(res$root))
  }, error = function(e) return(NA))
}

# ---------------------------------------------------------
# 3. Execution Loop (Tract by Tract)
# ---------------------------------------------------------

results_list <- list()

for (metric in METRICS) {
  for (tract in TRACTS) {
    for (hemisphere in c("L", "R")) {
      
      col_name <- paste(metric, tract, hemisphere, sep = "_")
      
      # Ensure column exists in dataframe
      if (!col_name %in% names(df)) next
      
      # Extract relevant data and rename for standard processing
      temp_df <- df %>%
        select(Template, all_of(col_name)) %>%
        rename(Value = !!sym(col_name)) %>%
        drop_na(Value, Template)
      
      k_groups <- n_distinct(temp_df$Template)
      if (k_groups < 2) next
      
      # Step 1: Bootstrap to find the 95% CI of the weighted Cohen's f
      boot_out <- boot(data = temp_df, statistic = calc_weighted_f, R = N_BOOTSTRAPS)
      
      valid_fs <- boot_out$t[!is.na(boot_out$t)]
      if (length(valid_fs) == 0) next
      
      median_f <- median(valid_fs)
      lower_f <- quantile(valid_fs, 0.025)
      upper_f <- quantile(valid_fs, 0.975)
      
      # Step 2: Power calculation using the CONSERVATIVE lower bound
      # This prevents the study from being underpowered due to pilot noise
      req_total_N <- solve_unbalanced_power(lower_f, k_groups)
      
      # Calculate exact per-group N based on your fixed 17:32:32 constraints
      req_group_1 <- ceiling(req_total_N * group_weights[1])
      req_group_2 <- ceiling(req_total_N * group_weights[2])
      req_group_3 <- ceiling(req_total_N * group_weights[3])
      
      # Store results
      results_list[[length(results_list) + 1]] <- data.frame(
        Metric_Tract = col_name,
        Median_Pilot_f = round(median_f, 3),
        Lower_Bound_f = round(lower_f, 3),
        Required_Total_N = req_total_N,
        Required_Group_1 = req_group_1,
        Required_Group_2 = req_group_2,
        Required_Group_3 = req_group_3
      )
    }
  }
}

# ---------------------------------------------------------
# 4. Output Generation
# ---------------------------------------------------------

final_power_df <- bind_rows(results_list)
print(final_power_df)

# Optional: write to CSV
# write.csv(final_power_df, "Corrected_Power_Analysis.csv", row.names = FALSE)