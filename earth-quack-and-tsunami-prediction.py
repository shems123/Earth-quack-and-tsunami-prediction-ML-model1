#!/usr/bin/env python
# coding: utf-8

# In[6]:


#earth-quake-and-tsunami-prediction ML model
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import requests, json


# In[7]:


#example CSV structure (magnitude, depth, latitude, longitude, tsunami)
df = pd.read_csv(r'C:\Users\shems\Desktop\earthquake_data_tsunami.csv')


# In[8]:


#displat data first 10 recordes
df.head(10)


# In[9]:


#remove missing data
df = df.dropna(subset=['magnitude', 'depth', 'tsunami'])


# In[10]:


#filter and out unrealistic values
df = df[(df['magnitude'] > 0) & (df['depth'] >= 0)]


# In[11]:


#feature engineering
#earth-quake-energy-release
df['energy'] = 10 ** (1.5 * df['magnitude'])


# In[12]:


#select features
X = df[['magnitude', 'depth', 'latitude', 'longitude', 'energy']]
y = df['tsunami']


# In[13]:


#split train-test
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)


# In[14]:


#scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


# In[15]:


#model training
#Random Forest allows us to measure how much each feature contributes
model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train_scaled, y_train)


# In[16]:


#model explanation
importances = model.feature_importances_
feature_names = X.columns

plt.figure(figsize=(8,5))
plt.barh(feature_names, importances)
plt.title('Feature Importance in Tsunami Prediction Model')
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.show()


# In[17]:


#validation performance
y_pred = model.predict(X_val_scaled)

print("Accuracy:", accuracy_score(y_val, y_pred))
print(classification_report(y_val, y_pred))

#confusion matrix
cm = confusion_matrix(y_val, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.show()


#ROC-AUC
probs = model.predict_proba(X_val_scaled)[:, 1]
print("ROC-AUC:", roc_auc_score(y_val, probs))


# In[20]:


#hyperparameter tuning
params = {
'n_estimators': [100, 200, 300],
'max_depth': [6, 10, 15],
'min_samples_split': [2, 5, 10]
}


grid = GridSearchCV(RandomForestClassifier(), params, scoring='f1', cv=3, verbose=2)
grid.fit(X_train_scaled, y_train)


best_model = grid.best_estimator_
y_best = best_model.predict(X_test_scaled)


print("Best Model Accuracy:", accuracy_score(y_test, y_best))
print(classification_report(y_test, y_best))


# In[ ]:




