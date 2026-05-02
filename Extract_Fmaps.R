# # Initialize -----------------------------------------------------------
library(BayesFactor) # needed to calculate Bayes factors
library(here) # needed to assign working directory for relative paths
library(tidyverse) # needed for importing, processing, and plotting data
library(lme4) # needed for using Error in aov for random effects

calc_BF <- function(Classical_F, datafile, Rscale) {  
    # classical F test
    if (Classical_F == 1){
        a <- aov(choice ~ regressor + Error(ID), data=datafile)
        F <- summary(a)[[1]][1, 4]
        p <- summary(a)[[1]][1, 5]

        # posthoc T test
        a_posthoc_t <- TukeyHSD(a)
        Tukey <- a_posthoc_t[[1]][,4]
        return( list(F, p, Tukey) )

    } else {
        # import data with columns 3 and 4 as factors and the other columns as numerics
        bayes_aov <- lmBF(choice ~ regressor + ID, data = datafile, whichRandom = "ID",  progress=FALSE, rscaleFixed = Rscale) # Bayesian ANOVA
        a <- extractBF(bayes_aov)
        BF <- a$bf[1]

        return( BF )
    }
}

Tasks <- c('Rubin', 'Motion', 'Auditory')
Rscale <- 1
save_flag <- 0
Classical_F <- 1


# # Load Task data -------------------------------------------------------------
N_subjects <- c()
for (task in Tasks) {
    # load data
    assign(task, read_csv( here( paste(task, '_predictiveness', coarsified_text, '.csv', sep='') ), show_col_types = FALSE) )
    nsub <- ncol( get(task) )
    N_subjects <- c(N_subjects, nsub)
}

all_subjects <- sum(N_subjects)
N_edges <- nrow(eval(parse(text = Tasks[1])))


# # # create template data -------------------------------------------------------------
# # datafile <- read_csv(here("Template_for_Ftest.csv"), col_types = "fn")
# # datafile = as.data.frame(datafile)
# # datafile$condition <- factor(datafile$condition) 


# # Run F test iterating on each edge data -------------------------------------------------------------
output <- data.frame()

print('_____________________________STARTED_____________________________')
for (edge in 1:N_edges) {
    if (edge %% 200 == 0){
        print( paste('- Edges complete:', edge) )
    }
    print( paste('- Edges complete:', edge) )

    # ----------------------------------- prep template data
    regressor <- c()
    counter <- 0
    choice <- c()
    for (task in Tasks) {
        counter <- counter + 1
        choice <- c(choice, as.matrix(eval(parse(text = task))[edge, 1:N_subjects[counter]]))
        # create regressor for F test
        regressor <- c(regressor, rep(counter, times=N_subjects[counter]))
    }

    ID <- seq(1, all_subjects, 1)
    df <- data.frame(ID, regressor, choice)
    df$ID <- factor(df$ID)
    df$regressor <- factor(df$regressor)
    # ----------------------------------- run F test
    results <- calc_BF(Classical_F, df, Rscale)
    if (Classical_F == 1){
        BF <- results[[1]]
        p <- results[[2]]
        Tukey <- results[[3]]

        row <- c(BF, p, as.vector(Tukey))
    } else {
        row <- as.vecotr(results)
    }

    # assign to output
    output <- rbind(output, row)
}

# # ----------------------------------- fix columns of the output
x <- c("F-value", "p-value", paste("Tukey_p_", Tasks[2], '_', Tasks[1], sep=''), paste("Tukey_p_", Tasks[3], '_', Tasks[1], sep=''), paste("Tukey_p_", Tasks[3], '_', Tasks[2], sep=''))
colnames(output) <- x

# # ----------------------------------- Save output
if (save_flag == 1) {
    print('saving...')
    if (Classical_F == 1){
        filename = paste('Classical_Fmap', coarsified_text, '_alledges.csv', sep='')
    } else{
        filename = paste('Fmap_r', Rscale, coarsified_text, '_alledges.csv', sep='')
    }
    write.csv(output, file=filename)
}
print('_____________________________FINISHED_____________________________')
