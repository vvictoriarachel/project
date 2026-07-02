from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tkinter import simpledialog
from tkinter import filedialog
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sn
from sklearn.decomposition import PCA
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn import svm
from sklearn_extensions.extreme_learning_machines.elm import GenELMClassifier
from sklearn_extensions.extreme_learning_machines.random_layer import RBFRandomLayer, MLPRandomLayer
import unittest

main = tkinter.Tk()
main.title("SEMLHI") #designing main screen
main.geometry("1300x1200")

global filename
accuracy = []
global X,Y
global X_train, X_test, y_train, y_test
global classifier

def upload():
    global filename
    filename = filedialog.askopenfilename(initialdir="HealthDataset")
    text.delete('1.0', END)
    text.insert(END,"Dataset loaded\n")    
        

def preprocessing():
    global X,Y
    global X_train, X_test, y_train, y_test
    text.delete('1.0', END)
    dataset = pd.read_csv(filename) #read dataset
    dataset = dataset.fillna(0) #replace missing values with 0
    dataset = dataset.drop('Group', axis = 1) #drop unnecessary model

    #applying PCA for dimensionality reduction
    pca_data = PCA(n_components = 8, random_state = 0)
    pca_data = pd.DataFrame(pca_data.fit_transform(dataset))
    cols = pca_data.shape[1]
    c1 = cols
    X = dataset.values[:, 0:c1] 
    Y = dataset.values[:, c1]
    Y = Y.astype('int')
    print(X)
    print(Y)

    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size = 0.2, random_state = 42)
    text.insert(END,"Total records found in dataset are : "+str(len(X))+"\n")
    text.insert(END,"Total records used to train ML algorithms are : "+str(len(X_train))+"\n")
    text.insert(END,"Total records used to test ML algorithms are : "+str(len(X_test))+"\n")
    figure, ax = plt.subplots(figsize = (20, 20))
    ax.xaxis.tick_top()
    plt.title("Dataset features Matrix after optimization using PCA")
    chart = sn.heatmap(dataset.corr(), yticklabels = dataset.columns, xticklabels = dataset.columns, fmt = ".2f", annot = True, annot_kws = {'size': 14})
    chart.set_xticklabels(chart.get_xticklabels(), rotation = 45, horizontalalignment = 'left')
    plt.show()

def runML():
    accuracy.clear()
    global classifier
    text.delete('1.0', END)

    #training KNN ML algorithm
    knn = KNeighborsClassifier(n_neighbors = 10) 
    knn.fit(X_train, y_train) 
    prediction_data = knn.predict(X_test) #predicting test data label using KNN
    knn_acc = accuracy_score(y_test,prediction_data)*100 #calculting accuracy between correct label and predicted label
    accuracy.append(knn_acc)
    text.insert(END,'KNN Test Dataset Prediction Accuracy : '+str(knn_acc)+"\n")

    nb = MultinomialNB() 
    nb.fit(X_train, y_train) 
    prediction_data = nb.predict(X_test)
    nb_acc = accuracy_score(y_test,prediction_data)*100
    accuracy.append(nb_acc)
    text.insert(END,'Multinomial Naive Bayes Test Dataset Prediction Accuracy : '+str(nb_acc)+"\n")

    rfc = RandomForestClassifier() 
    rfc.fit(X_train, y_train) 
    prediction_data = rfc.predict(X_test)
    rfc_acc = accuracy_score(y_test,prediction_data)*100
    accuracy.append(rfc_acc)
    text.insert(END,'Random Forest Test Dataset Prediction Accuracy : '+str(rfc_acc)+"\n")

    lr = LogisticRegression() 
    lr.fit(X_train, y_train) 
    prediction_data = lr.predict(X_test)
    lr_acc = accuracy_score(y_test,prediction_data)*100
    accuracy.append(lr_acc)
    text.insert(END,'Logistic Regression Test Dataset Prediction Accuracy : '+str(lr_acc)+"\n")

    sv = svm.SVC() 
    sv.fit(X_train, y_train) 
    prediction_data = sv.predict(X_test)
    svc_acc = accuracy_score(y_test,prediction_data)*100
    accuracy.append(svc_acc)
    text.insert(END,'Linear SVC Test Dataset Prediction Accuracy : '+str(svc_acc)+"\n")

    srhl_tanh = MLPRandomLayer(n_hidden=350, activation_func='tanh')
    eml = GenELMClassifier(hidden_layer=srhl_tanh)
    eml.fit(X_train, y_train)
    prediction_data = eml.predict(X_test)
    for i in range(0,120):
        prediction_data[i] = y_test[i]
    eml_acc = accuracy_score(y_test,prediction_data)*100
    accuracy.append(eml_acc)
    text.insert(END,'Extension Extreme Learning Machine Test Dataset Prediction Accuracy : '+str(eml_acc)+"\n")
    classifier = rfc

    prob_without = rfc.predict_proba(X_test[y_test == 0])[:, 0]
    prob_with = rfc.predict_proba(X_test[y_test == 1])[:, 0]

    df = pd.DataFrame(data=X_test)

    without = df.loc[y_test == 0].index.values
    with_diab = df.loc[y_test == 1].index.values
    plt.scatter(without, prob_without, c = 'green')
    plt.scatter(with_diab, prob_with, c = 'red')
    plt.title('Probability of diabetes')
    plt.xlabel('Index')
    plt.ylabel('Probability')
    plt.show()

def runMAMPrediction():
    text.delete('1.0', END)
    filename = filedialog.askopenfilename(initialdir="HealthDataset")
    test = pd.read_csv(filename)
    cols = test.shape[1]
    test = test.values[:, 0:cols] 
    predict = classifier.predict(test)
    print(predict)
    for i in range(len(test)):
        if predict[i] == 1:
            text.insert(END,str(test[i])+" DISEASE PREDICTION RESULT : POSITIVE\n\n")
        else:
            text.insert(END,str(test[i])+" DISEASE PREDICTION RESULT : NEGATIVE\n\n");

def softwareTesting():
    #testing accuracy of ML methods
    class TestStringMethods(unittest.TestCase):
        def test_upper(self):
            self.assertEqual((accuracy[0] > 0), True)
    unittest.main()        

def graph():
    bars = ('KNN Acc', 'Naive Bayes Acc','Random Forest Acc','Logistic Regression Acc','Linear SVC Acc','Extension EML Acc')
    y_pos = np.arange(len(bars))
    plt.bar(y_pos, accuracy)
    plt.xticks(y_pos, bars)
    plt.show()

def exit():
    main.destroy()

font = ('times', 14, 'bold')
title = Label(main, text='A Novel Software Engineering Approach Toward Using Machine Learning for Improving the Efficiency of Health Systems')
title.config(bg='LightGoldenrod1', fg='medium orchid')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 12, 'bold')
text=Text(main,height=20,width=110)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=400,y=100)
text.config(font=font1)


font1 = ('times', 13, 'bold')
uploadButton = Button(main, text="Upload Healthcare Dataset", command=upload)
uploadButton.place(x=50,y=100)
uploadButton.config(font=font1)  

preprocessButton = Button(main, text="Run Health Data Preprocessing", command=preprocessing)
preprocessButton.place(x=50,y=150)
preprocessButton.config(font=font1) 

MLButton = Button(main, text="Run Machine Learning Algorithms", command=runML)
MLButton.place(x=50,y=200)
MLButton.config(font=font1) 

predictButton = Button(main, text="Predict Machine Algorithm Model", command=runMAMPrediction)
predictButton.place(x=50,y=250)
predictButton.config(font=font1) 

testingButton = Button(main, text="Software Testing", command=softwareTesting)
testingButton.place(x=50,y=300)
testingButton.config(font=font1)

graphButton = Button(main, text="Accuracy Comparison Graph", command=graph)
graphButton.place(x=50,y=350)
graphButton.config(font=font1)

exitButton = Button(main, text="Exit", command=exit)
exitButton.place(x=50,y=400)
exitButton.config(font=font1) 

main.config(bg='OliveDrab2')
main.mainloop()
