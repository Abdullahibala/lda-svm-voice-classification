# LDA-and-SVM
Implementing Linear Discriminant Analysis Feature Reduction and Support Vector Machine Classifiers on Voice Clasification data set.

1. Linear Discriminant Analysis: 
# apply Linear Discriminant Analysis Feature Reduction with 10 most important components on the properly prepared and standard scaled features from the Voice classification data set with 30% test size for the split percentage, use the obtained reduced features to train,fit and predict on both Logistic Regression and Desicion Tree classifiers , report the accuracy percentages and use the trained models to obtain the confusion matrices and the classification report on the test part of the data set, plot the confusion matrices as a graphs.

Tip: the labels are in text form convert them into binary numeric form in order to properly work on classifiers.

Tip: use the plot_confusion_matrix method from sklearn.metrics as it is the cleanest approach to output the confusion matrix . 

	
2. Support Vector Machine Classification:
# apply Support Vector Machine Classifiers with Linear Kernel,3rd degree Polynomial Kernel,RBF"Gaussian" kernel on the feature reduced data obtained from the previous section, report the accuracy percentage and use the trained models to obtain the confusion matrices and the classification report on the test part of the data set, plot the confusion matrices as a graphs.
