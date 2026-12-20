## Learning about logistic regression and 
## implementing categorial machine learning models
# Data set consists of percentage returns for the S&P 500 stock index over 1,250 days, 
# from the beginning of 2001 until the end of 2005. 
# For each date, we have recorded the percentage returns 
# for each of the five previous trading days, Lag1 through Lag5
# Additional features of volume, today, and direction are included
#%% Imports and data load
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
import statsmodels.api as sm
import statsmodels.formula.api as smf

data = pd.read_csv("Smarket.csv")

#%% EDA
 # checking if there are any NAs
data.isna().any() #.any() checks over the entire column
data.shape # (1250,9)
data.describe()
# data is from 2001-2005 with 1250 obs
# therefore weekly obs
columns = ['Year', 'Lag1', 'Lag2', 'Lag3', 'Lag4', 'Lag5', 'Volume', 'Today',
       'Direction']

#%% Looking at target variable specifically
data["Direction"].value_counts()
#sns.pairplot(data=data, hue="Direction")
# Convert up/down to 1/0
y = (data["Direction"]=="Up").astype("int64")
x = sm.add_constant(data.drop(columns=["Direction", "Year", "Today"]))

#%% Analysis using logistic regression
logit_mod = sm.Logit(y,x)
logit_est = logit_mod.fit()
print(logit_est.summary()) #useful for more formal stats

#%% Change lib from statsmodels to scikit-learn
x = data.drop(columns=["Direction", "Year", "Today"])
y = data["Direction"]
log_reg = LogisticRegression()
log_reg.fit(x,y)

#%% See output from scikit-learn as a table of probabilities
log_reg_probs = log_reg.predict_proba(x)
# using classes from above log_reg
pd.DataFrame(log_reg_probs, columns=log_reg.classes_)

#%% Run some predictions
log_reg_pred = log_reg.predict(x)
# -1 allows us to use rows=length(log_red_pred)
pd.DataFrame(np.hstack((log_reg_probs, log_reg_pred.reshape(-1,1))), 
    columns= np.concatenate((log_reg.classes_, ["Prediction"]))) 

#%% Further analysis using confusion matrix and scoring
## A confusion matrix is a table that shows 
## how well a classification model or algorithm performs
## True Positives lie on the main diagonal
## Remember, type 1: wrongly predicts positive
## type 2: wrongly predicts negative
cm = pd.DataFrame(confusion_matrix(y, log_reg_pred),
             columns=["PredDown", "PredUp"], 
             index=["ActualDown", "ActualUp"])

acc_score = (144+507)/(458+141+144+507) # ~ 0.52
#log_reg.score()

#%% Train-test split to remove data leakage above
train = (data["Year"]<2005)
x_train = data[train].drop(columns=["Direction", "Year", "Today"])
y_train = data.loc[train, "Direction"]
# ~ tilde acts as a compliment
x_test = data[~train].drop(columns=["Direction", "Year", "Today"])
y_test = data.loc[~train, "Direction"]

#%% Fit training data and score on test data
log_reg.fit(x_train, y_train)
log_reg.score(x_test, y_test) # ~ 0.49

#%% Be more specific by reducing lags
train = (data["Year"]<2005)
x_train = data.loc[train, ["Lag1", "Lag2"]]
y_train = data.loc[train, ["Direction"]]

x_test = data.loc[~train, ["Lag1", "Lag2"]]
y_test = data.loc[~train, ["Direction"]]

log_reg.fit(x_train, y_train)
log_reg.score(x_test, y_test) # ~ 0.56

## We see a slight improvement by reducing 
## the number of variables to consider but this
## still isnt very useful since we dont know 
## how much the up/down movement will be

#%% LDA
lda = LinearDiscriminantAnalysis()
lda.fit(x_train, y_train)
lda.score(x_test, y_test)
lda.means_ 
# average of each predictor within each class, 
# and are used by LDA as estimates of mu
lda.classes_ # confirm which entries correspond to which inputs 
lda.priors_ # p(down) = 0.492, p(up) = 0.508

## LDA algorithms model the data distribution for each 
# class and use Bayes' theorem to classify new data points
# LDA better than logit when classes are well separated; 
# when small number of obs and dists are close to normal

# Maximises the distance between the means of different classes
# Minimizes the spread or variance within each individual class
# Compared to PCA, LDA is *built off* using class labels for optimisation
# function looks like: (u_1 - u_2)^2 / (s_1^2 - s_2^2) and optimise for max 


#%% QDA analysis
qda = QuadraticDiscriminantAnalysis()
qda.fit(x_train, y_train)
pd.Series(qda.priors_, index=qda.classes_)
qda.score(x_test, y_test) # ~0.6
# classification rule is max likelihood using 
# z-score for multivariate distributions (mahalanobis distance)
# difference to LDA --> can handle multiple covariances whereas
# LDA can only handle one

# %% KNN analysis
x = [4,5,10,4,3,11,14,8,10,12]
y= [21,19,24,17,16,25,24,22,21,21]
classes = [0,0,1,0,0,1,1,0,1,1]
plt.scatter(x,y, c=classes)
#%% Zip then split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
data = list(zip(x,y))
knn = KNeighborsClassifier(n_neighbors=1)
# make sure to use odd numbers to have a tiebreaker
knn.fit(data, classes)

#%% Test
new_x = 8
new_y = 21
new_point = [(new_x, new_y)]
pred = knn.predict(new_point)
# to see new point in scatter
plt.scatter(x+[new_x],y+[new_y], c=classes+[pred[0]])
plt.text(x=new_x-1, y=new_y-1.5, s=f"New point\nClass:{pred[0]}")

#%%  KNN setup
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(data, classes)
pred = knn.predict(new_point)
print(pred) # ~ prediction changed from class 0 to 1!
plt.scatter(x+[new_x],y+[new_y], c=classes+[pred[0]])
plt.text(x=new_x-1, y=new_y-1.5, s=f"New point\nClass:{pred[0]}")

#%% KNN on our actual data
np.random.seed(1)
knn_1 = KNeighborsClassifier(n_neighbors = 1)
knn_1.fit(x_train, y_train)
knn_1.score(x_test, y_test) # 0.5

#%% KNN on a higher n_neighbours
np.random.seed(1)
scores = []
for i in range(1,16,2): #note step by 2 for odd numbers
    knn_1 = KNeighborsClassifier(n_neighbors = i)
    knn_1.fit(x_train, y_train)
    scores.append(knn_1.score(x_test, y_test))
plt.plot(range(1,16,2), scores) # Peaks at 4 and 11. Worst at 7.. Looks like a big "M"

#%% Naive bayes classifier
from sklearn.naive_bayes import GaussianNB
nb = GaussianNB()
nb.fit(x_train, y_train)

#%% NB Evaluation
nb.score(x_test, y_test) # ~ 0.595
# %%

