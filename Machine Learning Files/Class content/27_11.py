#%% Imports
import pandas as pd
import numpy as np
from sklearn import svm 
import matplotlib.pyplot as plt
import seaborn as sns

recipes  = pd.read_csv(r"recipes_muffins_cupcakes.csv")

#%% Plot innit
# sidenote that this seaborn is a fire way to plot stuff holy
# sns.lmplot(x="Flour", y="Sugar", data=recipes, fit_reg=False, hue="Type") 
# sns.lmplot(x="Sugar", y="Butter", data=recipes, fit_reg=False, hue="Type") 
# sns.pairplot(recipes) 
# sugar+butter and sugar+flour seem like good candidates for svm  

####### Lets go modelling 
# Lots of ways to classify: SVM, KNN, log regression etc.
#%% Define params and target
# Dont forget interior brackets boy
sugar_butter = recipes[["Sugar", "Butter"]].values
y = np.where(recipes["Type"]=="Muffin", 0, 1)

#%% SVM (SVC for classifier innit)
# SVM is an interesting classifier. Basically takes the datapoints
# and finds the line which separates the classes with the widest margins
# Decision line is median between the sets and datapoints 
# on the width margins are considered 'supports' since they hold
# up the entire classifer
model = svm.SVC(kernel="linear")
model.fit(sugar_butter, y) # regressor first and then target 

#%% Retriving coefficients of SVC line
w = model.coef_[0]
a = -w[0]/w[1]
xx = np.linspace(5,30)
yy = a * xx - (model.intercept_[0] / w[1])
sns.lmplot(x="Sugar", y="Butter", data=recipes, fit_reg=False, hue="Type")
plt.plot(xx, yy, color="black", label="SVC Decision line")
plt.legend(loc="upper right")

#%% Show the margins of SVC
b = model.support_vectors_[0]
yy_down = a * xx + (b[1] -a*b[0] )
b = model.support_vectors_[-1]
yy_up = a * xx + (b[1] -a*b[0] )

sns.lmplot(x="Sugar", y="Butter", data=recipes, fit_reg=False, hue="Type")
plt.plot(xx, yy, color="black", label="SVC Decision line")
# Plot margins 
plt.plot(xx, yy_down, color="black", label="Lower")
plt.plot(xx, yy_up, color="black", label="Upper")

#%% Prediction

sns.lmplot(x="Sugar", y="Butter", data=recipes, fit_reg=False, hue="Type")
plt.plot(xx, yy, color="black", label="SVC Decision line")
# Some random new point -> visual inspection in 2D is easy
plt.plot(12,12,"go") 
# but what about more..

#%% Define a function to use the binary category of the model
def muffin_or_cupcake(butter, sugar):
    if(model.predict([[butter, sugar]]))==0:
        print("You're looking at a muffin recipe")
    else:
        print("Cupcake recipe innit")

muffin_or_cupcake(25,25)

#%% Expanding modelling to other ingredients
temp_list = "Flour	Milk	Sugar	Butter	Egg	Baking Powder	Vanilla	Salt"
ingr = temp_list.split("	")
all_ingredients = recipes[ingr]
model.fit(all_ingredients, y)
################ Changing dataset to original recipes
# %% Shock horror - original dataset messes with cleaned data SVC line
recipes_original  = pd.read_csv(r"recipes_muffins_cupcakes_original.csv")
sns.lmplot(x="Sugar", y="Butter", data=recipes_original, fit_reg=False, hue="Type")

sugar_butter_orig = recipes_original[["Sugar", "Butter"]].values
y = np.where(recipes_original["Type"]=="Muffin", 0, 1)

#%% Fit to original recipes list
model = svm.SVC(kernel="linear", C=0.1) 
#Playing with class weight (C) applies higher penalty to specific class
model.fit(sugar_butter_orig, y) # regressor first and then target 

#%% Get ya coefficients

w = model.coef_[0]
a = -w[0]/w[1]
xx = np.linspace(5,30)
yy = a * xx - (model.intercept_[0] / w[1])

b = model.support_vectors_[0]
yy_down = a * xx + (b[1] -a*b[0] )
b = model.support_vectors_[-1]
yy_up = a * xx + (b[1] -a*b[0] )

sns.lmplot(x="Sugar", y="Butter", data=recipes_original, fit_reg=False, hue="Type")
plt.plot(xx, yy, color="black", label="SVC Decision line")
# Plot margins ... TBC
plt.plot(xx, yy_down, color="black", label="Lower")
plt.plot(xx, yy_up, color="black", label="Upper")

# %%
