# # Initialize -----------------------------------------------------------
library(here) # needed to assign working directory for relative paths
library(tidyverse) # needed for importing, processing, and plotting data
library(emmeans)
library(nlme)


# # Functions -----------------------------------------------------------
calc_BF <- function(datafile, Add_covariates) {  
    if (Add_covariates == 1){
        model <- lme(predictiveness ~ regressor + age + sex, random = ~1|ID, data = datafile)
    }
    else{
        model <- lme(predictiveness ~ regressor, random = ~1|ID, data = datafile)
    }

    # Perform Tukey's post hoc test
    tukey_results <- emmeans(model, specs = pairwise ~ regressor)

    # Extract F and p-values from ANOVA
    anova_summary <- anova(model)
    anova_f_value <- anova_summary$"F-value"[grep("^regressor", rownames(anova_summary))]
    anova_p_value <- anova_summary$"p-value"[grep("^regressor", rownames(anova_summary))]

    # Extract Tukey's test results
    tukey_summary <- summary(tukey_results)
    tukey_comparisons <- tukey_summary$contrasts$`contrast`
    tukey_t_values <- tukey_summary$contrasts$`t.ratio`
    tukey_p_values <- tukey_summary$contrasts$`p.value`

    # Concatenate the F and p-values from ANOVA with Tukey's t-values and p-values
    # Store the components in a list
    output_list <- list(anova_f_value = anova_f_value,
                        anova_p_value = anova_p_value,
                        tukey_t_values = c(tukey_t_values),
                        tukey_p_values = c(tukey_p_values),
                        tukey_comparisons = c(tukey_comparisons)
                        )

    return(output_list)
}



# # Parameters -----------------------------------------------------------
Tasks <- c('Rubin', 'Motion', 'Auditory')
is_coarsified <- 1
save_flag <- 1
Add_covariates <- 0 # change to zero for comparison

# Covariates — fill c() before Add_covariates <- 1 (Motion n=12, Auditory n=11; sex 0/1).
AGE_MOTION <- c()    # put Motion ages here
AGE_AUDITORY <- c()  # put Auditory ages here
SEX_MOTION <- c()    # put Motion sex codes here
SEX_AUDITORY <- c()  # put Auditory sex codes here

if (is_coarsified) {
    coarsified_text <- '_coarsified'
} else {
    coarsified_text <- ''
}
print(coarsified_text)





# # Create covariates -----------------------------------------------------
if (Add_covariates == 1){
    age <- c(as.matrix(AGE_MOTION), as.matrix(AGE_AUDITORY))
    sex <- c(as.matrix(SEX_MOTION), as.matrix(SEX_AUDITORY))
}


# # Load Task data -------------------------------------------------------------
N_subjects <- c()
for (task in Tasks) {
    # Read the CSV file
    file_path <- here(paste(task, '_predictiveness', coarsified_text, '.csv', sep=''))
    print(paste("Reading file:", file_path))
    
    assign(task, read_csv(file_path, show_col_types = FALSE))
    # assign(task, read_csv( here( paste(task, '_predictiveness', coarsified_text, '.csv', sep='') ), show_col_types = FALSE) )
    
    nsub <- ncol( get(task) )
    N_subjects <- c(N_subjects, nsub)
}

all_subjects <- sum(N_subjects)
N_edges <- nrow(eval(parse(text = Tasks[1])))


# # Run F test iterating on each edge data -------------------------------------------------------------
print('_____________________________STARTED_____________________________')
output <- data.frame()
for (edge in 1:N_edges) {
    if (edge %% 20 == 0){
        print( paste('- Edges complete:', edge) )
    }

    # ----------------------------------- prep data for anova
    regressor <- c()
    counter <- 0
    predictiveness <- c()
    for (task in Tasks) {
        counter <- counter + 1
        predictiveness <- c(predictiveness, as.matrix(eval(parse(text = task))[edge, 1:N_subjects[counter]]))
        regressor <- c(regressor, rep(counter, times=N_subjects[counter]))
    }
    ID <- seq(1, all_subjects, 1)

    # make categorical variables as factors for the model
    if (Add_covariates == 1){
        df <- data.frame(ID, regressor, age, sex, predictiveness)
        df$sex <- factor(df$sex)
    }
    else {
        df <- data.frame(ID, regressor, predictiveness)
    }

    df$regressor <- factor(df$regressor, levels=seq_along(1:length(Tasks)), labels=Tasks)
    df$ID <- factor(df$ID)


    # ----------------------------------- run ANOVA test
    output_list <- calc_BF(df, Add_covariates)
    tukey_comparisons <- output_list$tukey_comparisons

    # ----------------------------------- put together the results of ANOVA
    this_row <- data.frame(
        t(
        c(
        edge,
        output_list$anova_f_value,
        output_list$anova_p_value,
        unlist(output_list$tukey_t_values),
        unlist(output_list$tukey_p_values)
        )
        )
    )
    
    tukey_comparisons = c(unlist(tukey_comparisons))

    # ----------------------------------- Append results to the growing data frame
    if (is.null(output)) {
        output <- this_row
    } else {
        output <- rbind(output, this_row)
    }

}


# # ----------------------------------- fix columns of the output
anova_column_names <- c("Edge index", "f_value_ANOVA", "p_value_ANOVA")
tukey_t_column_names <- paste0("t_value_Tukey: ", tukey_comparisons)
tukey_p_column_names <- paste0("p_value_Tukey: ", tukey_comparisons)
all_column_names <- c(anova_column_names, tukey_t_column_names, tukey_p_column_names)
colnames(output) <- all_column_names

# # ----------------------------------- Save output
if (save_flag == 1) {
    print('saving...')
    filename = paste('Classical_Fmap', '_alledges_WithCovariates_AddCovariates', Add_covariates, coarsified_text, '.csv', sep='')
    # filename = paste('Classical_Fmap', '_alledges.csv', sep='')
    write.csv(output, file=filename)
}

print('_____________________________FINISHED_____________________________')