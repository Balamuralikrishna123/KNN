

library(gmodels)#library for crosstable creation
# Load the library
library(caret)#for confusion matrix
library(class)    # for k-NN


#find the file path
getwd()

#importing the .CSV of FAKEBILLS file that downloaded from the kaggle and i just used the sep for better structutre
fake <- read.csv("fake_bills.csv", sep = ";", stringsAsFactors = FALSE)

#loooking at the structure of the data with strcommand
 str(fake)
 
 # Step 4: Handle missing values (remove any rows with NA) in another case
 #not to loose row values we can replace with mean values 
 #but iam at begining so i removed the na all rows
 fake <- na.omit(fake)
 
 
 
 
 
 #in my data the target variable is charecter i can continue further but factor 
 fake$is_genuine_num <- ifelse(fake$is_genuine == "True", 1, 0)
 
 # Convert numeric to factor for classification
 fake$is_genuine <- factor(fake$is_genuine_num,
                           levels = c(0,1),
                           labels = c("fake","Genuine"))
 
 # Verification
 str(fake$is_genuine)
 table(fake$is_genuine)
 round(prop.table(table(fake$is_genuine))*100,1)
 
 
 #normalization
 normalize <- function(x) {
   (x - min(x)) / (max(x) - min(x))
 }
 
 # Apply normalization to numeric columns only
 fake_n <- as.data.frame(lapply(fake[, c("diagonal","height_left","height_right",
                                         "margin_low","margin_up","length")],                                normalize))
 
 # Checking summary 
 summary(fake_n)
 
 
 #Split dataset into training and test set
 
 set.seed(123)  # reproducibility
 
 # Randomly split using createDataPartition to ensure both classes are in train/test
 index <- createDataPartition(fake$is_genuine, p = 0.7, list = FALSE)
 
 fake_train <- fake_n[index, ]
 fake_test  <- fake_n[-index, ]
 
 fake_train_labels <- fake$is_genuine[index]
 fake_test_labels  <- fake$is_genuine[-index]
 
 # Check for missing values (should be 0)
 sum(is.na(fake_train))
 sum(is.na(fake_test))
 
 # Check class distribution
 table(fake_train_labels)
 table(fake_test_labels)
 
 
 #Train k-NN model
 fake_test_pred <- knn(train = fake_train,
                       test  = fake_test,
                       cl    = fake_train_labels,
                       k = 5)
 
 #Evaluate model
 # Confusion matrix
 confusionMatrix(fake_test_pred, fake_test_labels)
 
 # CrossTable (detailed counts)
 CrossTable(x = fake_test_labels, y = fake_test_pred, prop.chisq = FALSE)
 
 
 #Try multiple values of k to find best accuracy
 k.optm <- numeric(20)
 
 for(i in 1:20){
   knn.mod <- knn(fake_train, fake_test, fake_train_labels, k=i)
   k.optm[i] <- 100 * sum(fake_test_labels == knn.mod)/length(fake_test_labels)
   cat("k =", i, "Accuracy =", k.optm[i], "%\n")
 }
 
 # After checking output, pick the k with highest accuracy and re-run
 best_k <- which.max(k.optm)
 cat("Best k =", best_k, "with Accuracy =", k.optm[best_k], "%\n")
 
 fake_test_pred <- knn(fake_train, fake_test, fake_train_labels, k = best_k)
  
 # Final confusion matrix
 confusionMatrix(fake_test_pred, fake_test_labels)
 CrossTable(x = fake_test_labels, y = fake_test_pred, prop.chisq = FALSE)
 
 