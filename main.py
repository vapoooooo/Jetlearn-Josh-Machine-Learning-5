#decision tree algorithm

import pandas as pd  
import matplotlib.pyplot as plt  
import seaborn as sns  

data = pd.read_csv('car.csv')
data.columns = ('sales','maintainence','doors','persons','boot_space','safety','class')

print(data.info())

from sklearn.preprocessing import LabelEncoder 
label_encoder = LabelEncoder()

data['sales'] = label_encoder.fit_transform(data['sales'])
data['maintainence'] = label_encoder.fit_transform(data['maintainence'])
data['doors'] = label_encoder.fit_transform(data['doors'])
data['persons'] = label_encoder.fit_transform(data['persons'])
data['boot_space'] = label_encoder.fit_transform(data['boot_space'])
data['safety'] = label_encoder.fit_transform(data['safety'])
data['class'] = label_encoder.fit_transform(data['class'])

x = data[['sales','maintainence','doors','persons','boot_space','safety']]
y = data['class']

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size = 0.2, random_state = 2)

from sklearn.tree import DecisionTreeClassifier
classifier = DecisionTreeClassifier(criterion = 'entropy', random_state = 0)
classifier.fit(x_train, y_train)

y_pred = classifier.predict(x_test)

from sklearn.metrics import confusion_matrix

matrix = confusion_matrix(y_test, y_pred)

sns.heatmap(matrix,annot = True, fmt = 'd')
plt.title('confusion matrix')
plt.xlabel('predicted')
plt.ylabel('correct')
plt.show()
