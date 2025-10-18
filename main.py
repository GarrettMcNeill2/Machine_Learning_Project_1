from sklearn.preprocessing import StandardScaler
import pandas 
import numpy as np
from math import sqrt

# load in data 
from ucimlrepo import fetch_ucirepo 

scaler = StandardScaler()

print("Loading Data Sets...")
# import data sets 
wine = fetch_ucirepo(id=109) 
iris = fetch_ucirepo(id=53) 
breast_cancer = fetch_ucirepo(id=17)

print("Data Sets Loaded In")
print("--------------")

# load into data frames 
wine_features = pandas.DataFrame(wine.data.features)
# we standardize the features since some of the stretch really far 
wine_features = pandas.DataFrame(
    scaler.fit_transform(pandas.DataFrame(wine.data.features)),
    columns=wine_features.columns
)
wine_features.name = "Wine Features"
wine_labels = pandas.DataFrame(wine.data.targets)
iris_features = pandas.DataFrame(iris.data.features)
iris_features.name = "Iris Features"
iris_labels = pandas.DataFrame(iris.data.targets)
breast_cancer_features = pandas.DataFrame(breast_cancer.data.features)
breast_cancer_labels = pandas.DataFrame(breast_cancer.data.targets)

def randomize(feature_data , label_date, seed = 17) : 
    np.random.seed(seed)
    random_indices = np.random.permutation(feature_data.index)
    feature_data = feature_data.reindex(random_indices).reset_index(drop=True)
    label_date = label_date.reindex(random_indices).reset_index(drop=True)
    return feature_data, label_date

wine_features, wine_labels = randomize(wine_features, wine_labels)
iris_features, iris_labels = randomize(iris_features, iris_labels)
breast_cancer_features, breast_cancer_labels = randomize(breast_cancer_features, breast_cancer_labels)


# Helper functions for kNN
#-------------------------------#

# Both distance functions have the same input / output
# Input : Given two arrays compute the distance 
# Output : Float parameter based on distance 
def distance_euclidian(vector1, vector2) : 
    distance = 0
    # just check that distances are equal ( just in case )
    if len(vector1) != len(vector2) : 
        print("Error computing distance : Vector lengths not equal")
        return -1

    # for int i in vector1.size() compute distance squared 
    for i in range(len(vector1)) : 
        distance += (vector1[i] - vector2[i]) ** 2
    
    # return square root of entire distance 
    return sqrt(distance)


def distance_manhatten(vector1, vector2) : 
    distance = 0

    # just check that vector lengths are equal 
    if len(vector1) != len(vector2) : 
        print("Error computing distance : Vector lengths not equal")
        return -1

    # for i in vectors compute distance and add it to total distance 
    for i in range(len(vector1)) : 
        distance += abs(vector1[i] - vector2[i])
    
    return distance


# get the k nearest neighbors to a specific vector (data point)
# return array of nearest neighboor vectors
# Input : k specifies how many neighboors we care about, training range specifeis how many 
# rows we train on of the data set, data_set is ref to dataframe and 
# for distance mode 0 specifies euclidean and 1 specifies manhatten
# Output : a array of the k closest indexes in the data frame. 
def nearest_neighbors(k : int, test_row : list,  training_range : list, data_set : pandas.DataFrame, distance_mode : int) : 
    # holds distances in tuples structured as (row index, distance to test point)
    distances = []
    # for all rows in training data, compute distance to our test row ( 0 -> training_range - 1 rows)
    for i in range(training_range) : 
        # get train row 
        train_row = data_set.iloc[i].to_numpy()

        new_distance = -1
        if distance_mode == 1: 
            new_distance = distance_manhatten(test_row, train_row)
        elif distance_mode == 0: 
            new_distance = distance_euclidian(test_row, train_row)

        # push new distance into distances 
        distances.append((i, new_distance))

    # sort the rows 
    distances.sort(key=lambda x: x[1])

    # return array of closest k vectors 
    return distances[:k]


# return label that was predicted 
# Input : k is the number of neighbors , training range is how much of the data set we train on, data_set is the data frame of features 
# label set is the data frame of the labels, distance mode is what kind of distance we use ( 0 euclidean, 1 manhatten)
# Output : the label that was predicted
def predict_label (k : int, test_row : list, training_range : int, data_set : pandas.DataFrame, label_set : pandas.DataFrame, distance_mode : int) : 
    # gather the distances for our point , is a list of tuples ( index, distance )
    neighbors = nearest_neighbors(k, test_row, training_range, data_set, distance_mode)
    # for each neighbor count frequenct of its label 
    labels = {}
    for i in neighbors : 
        # get row in label table using iloc
        curr_label = label_set.iloc[i[0],0]
        if curr_label in labels : 
            labels[curr_label] += 1
        else : 
            labels[curr_label] = 1
    
    return max(labels, key=labels.get)



# use kNN to learn 
# Input : k is the number of neighbors , training range is how much of the data set we train on, data_set is the data frame of features 
# label set is the data frame of the labels, distance mode is what kind of distance we use ( 0 euclidean, 1 manhatten)
# data start is the starting index of the test data and data end is the ending index of the test data
# Output : a list of tuples structured as (row index, predicted label)
def kNN_learn(k, training_range, data_start, data_end,  data_set, label_set, distance_mode) : 
    predictions : list = []

    # for all indexes in test data set predict the label
    for i in range(data_start, data_end) :
        if (i - data_start) % 100 == 0 and i != data_start : 
            print("Predicted ", i - data_start, " out of ", data_end - data_start, " rows") 
        
        # get current row from the data frame
        current_row = data_set.iloc[i].to_numpy()
        # predict the label
        predicted_label = predict_label(k, current_row, training_range, data_set, label_set, distance_mode)
        # add row index and prediction to predictions
        predictions.append((i, predicted_label))

    return predictions


# Given a array of predicted labels and their rows, compare against actual labels and keep track of results 
# return tuples structued (f1_weighted, f1_unweighted)
def evaluate (predcition_set : list, label_set : pandas.DataFrame) : 
    # keep track of true positives, false positives, false negatives for each label
    # keep dict where key is label and value is array [tp, tn, fp, fn]
    metrics : dict = {}
    for i in predcition_set : 
        actual_label = label_set.iloc[i[0],0]
        predicted_label = i[1]

        # if actual label not in metrics add it 
        if actual_label not in metrics : 
            metrics[actual_label] = [0,0,0,0]
        
        # if predicted label not in metrics add it 
        if predicted_label not in metrics : 
            metrics[predicted_label] = [0,0,0,0]

        # if actual and predicted are the same we have a true positive
        if actual_label == predicted_label : 
            metrics[actual_label][0] += 1
            for key in metrics : 
                if key != actual_label : 
                    metrics[key][1] += 1 
        else : 
            # we have a false positive for the predicted label
            metrics[predicted_label][2] += 1
            # we have a false negative for the actual label
            metrics[actual_label][3] += 1
    #print("---------------")
    #for key in metrics : 
       #print("Label ", key, " : TP = ", metrics[key][0], " FP = ", metrics[key][1], " FN = ", metrics[key][2])

    # now calculate precision, recall, f1 for each label
    f1_scores : dict = {}
    prec_scores : dict = {}
    recall_scores : dict = {}
    acc_scores : dict = {}
    for label in metrics : 
        tp = metrics[label][0]
        tn = metrics[label][1]
        fp = metrics[label][2]
        fn = metrics[label][3]

        precision = 0
        recall = 0
        f1 = 0
        accuracy = 0

        if (tp + fp) != 0 : 
            precision = tp / (tp + fp)
        
        if (tp + fn) != 0 : 
            recall = tp / (tp + fn)
        
        if (precision + recall) != 0 : 
            f1 = 2 * (precision * recall) / (precision + recall)
        if (tp + tn + fp + fn) != 0 : 
            accuracy = (tp + tn) / (tp + tn + fp + fn)
            # record scores 
        prec_scores[label] = precision
        recall_scores[label] = recall
        acc_scores[label] = accuracy   
        f1_scores[label] = f1
    
    # compute weighted and unweighted f1 scores
    prec_unweighted = 0
    prec_weighted = 0
    recall_unweighted = 0
    recall_weighted = 0
    acc_unweighted = 0
    acc_weighted = 0
    f1_weighted = 0
    f1_unweighted = 0
    total_predictions = len(predcition_set)
    for label in f1_scores : 
        prec_unweighted += prec_scores[label]
        recall_unweighted += recall_scores[label]
        acc_unweighted += acc_scores[label]
        f1_unweighted += f1_scores[label]
        # weight by number of actual instances of this label
        actual_count = metrics[label][0] + metrics[label][2]
        f1_weighted += f1_scores[label] * (actual_count / total_predictions)
        prec_weighted += prec_scores[label] * (actual_count / total_predictions)
        recall_weighted += recall_scores[label] * (actual_count / total_predictions)
        acc_weighted += acc_scores[label] * (actual_count / total_predictions)

    f1_unweighted /= len(f1_scores)
    prec_unweighted /= len(prec_scores)
    recall_unweighted /= len(recall_scores)
    acc_unweighted /= len(acc_scores)
    return (f1_weighted, f1_unweighted, prec_weighted, prec_unweighted, recall_weighted, recall_unweighted, acc_weighted, acc_unweighted)


def validate (train_end, validate_start, validate_end, feature_set, label_set, distance_mode, output ) : 
    
    k_upper_bound = int(sqrt(validate_end))
    k_begin = 1
    best_k = 1
    best_f1 = 0
    for i in range(k_begin, k_upper_bound + 1) : 
        if output : 
            print("Validating for k = ", i)
        predictions = kNN_learn(i, train_end, validate_start, validate_end, feature_set, label_set, distance_mode)
        f1 = evaluate(predictions, label_set)
        if output : 
            print("F1 Scores (Weighted, Unweighted) : ", f1)
        if f1[0] >= best_f1 : 
            best_f1 = f1[0]
            best_k = i
    return best_k
            
# Learn for wine data
wine_rows, wine_cols = wine_features.shape
wine_train_end = int(0.65 * wine_rows)
wine_validate_start = wine_train_end
wine_validate_end = int(0.80 * wine_rows)
wine_test_start = wine_validate_end
wine_test_end = wine_rows
print("Running kNN on Wine Data")

# learn 
wine_best_k = validate(wine_train_end, wine_validate_start, wine_validate_end, wine_features, wine_labels, 0, False)
print("Best k found : ", wine_best_k)
wine_predictions = kNN_learn(wine_best_k, wine_train_end, wine_test_start, wine_test_end , wine_features, wine_labels, 0)
            
# evaluate
wine_f1 = evaluate(wine_predictions, wine_labels)
print("Wine F1 Scores (Weighted, Unweighted) : ", wine_f1[0:2])
print("Wine Precision Scores (Weighted, Unweighted) : ", wine_f1[2:4])
print("Wine Recall Scores (Weighted, Unweighted) : ", wine_f1[4:6])
print("Wine Accuracy Scores (Weighted, Unweighted) : ", wine_f1[6:8])

# learn from iris data 
print("Running kNN on Iris Data")
iris_rows, iris_cols = iris_features.shape
iris_train_end = int(0.7 * iris_rows)
iris_validate_start = iris_train_end
iris_validate_end = int(0.80 * iris_rows)
iris_test_start = iris_validate_end
iris_test_end = iris_rows

# Run with euclidian distance
iris_best_k = validate(iris_train_end, iris_validate_start, iris_validate_end, iris_features, iris_labels, 0, False)
print("Best k found : ", iris_best_k)
iris_predictions_euc = kNN_learn(iris_best_k, iris_train_end, iris_test_start, iris_test_end , iris_features, iris_labels, 0)

# Run with manhatten distance 
iris_best_k = validate(iris_train_end, iris_validate_start, iris_validate_end, iris_features, iris_labels, 1, False)
print("Best k found : ", iris_best_k)
iris_predictions_man = kNN_learn(iris_best_k, iris_train_end, iris_test_start, iris_test_end , iris_features, iris_labels, 1)
            
# evaluate
iris_f1 = evaluate(iris_predictions_euc, iris_labels)
print("Iris F1 Scores using Euclidian Distance")
print("Iris F1 Scores using (Weighted, Unweighted) : ", iris_f1[0:2]) 
print("Iris Precision Scores (Weighted, Unweighted) : ", wine_f1[2:4])
print("Iris Recall Scores (Weighted, Unweighted) : ", wine_f1[4:6])
print("Iris Accuracy Scores (Weighted, Unweighted) : ", wine_f1[6:8])

iris_f1 = evaluate(iris_predictions_man, iris_labels)
print("Iris F1 Scores using Manhatten Distance")
print("Iris F1 Scores using (Weighted, Unweighted) : ", iris_f1[0:2]) 
print("Iris Precision Scores (Weighted, Unweighted) : ", wine_f1[2:4])
print("Iris Recall Scores (Weighted, Unweighted) : ", wine_f1[4:6])
print("Iris Accuracy Scores (Weighted, Unweighted) : ", wine_f1[6:8])

#-------------------------------#


#Helper functions for perceptron
#-------------------------------#
# Represent B as negative and M as positive for classification
# Input is array of features, label ( as -1 or 1), and weights as array 
def train_point(features, label, weights, m) : 
    # first predict point 
    total = 0
    finished = False
    while not finished : 
        # take our dot product 
        total = 0
        for i in range(len(features)) : 
            total += features[i] * weights[i]
        if label * total <= 0 : 
            m += 1
            # update our weights 
            for j in range(len(weights)) : 
                weights[j] += label * features[j]
        else : 
            finished = True
    return weights, m

def train_perceptron(feature_data, label_data, training_end, weights, iter_limet = 1000) : 
    # for each point in the data, train upon weights 
    
    iter = 0
    while True : 
        m = 0
        for i in range(training_end) : 
            current_label = label_data.iloc[i,0]
            if current_label == "M" :
                current_label = 1
            elif current_label == "B" :
                current_label = -1
            weights, m = train_point(feature_data.iloc[i].to_numpy(), current_label, weights, m)
        if m <= 0 or iter >= iter_limet: 
            break
        else :
            iter += 1

    return weights



breast_cancer_rows, breast_cancer_cols = breast_cancer_features.shape
breast_cancer_train_end = int(0.8 * breast_cancer_rows)
breast_cancer_weights = [0] * breast_cancer_cols
print("Training Perceptron")
breast_cancer_weights = train_perceptron(breast_cancer_features, breast_cancer_labels, breast_cancer_train_end, breast_cancer_weights)

# test perceptron 
predictions = []

print("Testing Perceprton")
# for all points in the test set 
for i in range(breast_cancer_train_end, breast_cancer_rows) :
    # get our prediction 
    total = 0
    current_row = breast_cancer_features.iloc[i].to_numpy()
    for j in range(len(breast_cancer_weights)) :
        total += current_row[j] * breast_cancer_weights[j]
    if total >= 0 : 
        predictions.append((i, "M"))
    else : 
        predictions.append((i, "B"))

print("Evaluating Perceprton")
# evaluate
breast_cancer_f1 = evaluate(predictions, breast_cancer_labels)
print("Breast Cancer F1 Scores (Weighted, Unweighted) : ", breast_cancer_f1[0:2])
print("Breast Cancer Precision Scores (Weighted, Unweighted) : ", wine_f1[2:4])
print("Breast Cancer Recall Scores (Weighted, Unweighted) : ", wine_f1[4:6])
print("Breast Cancer Accuracy Scores (Weighted, Unweighted) : ", wine_f1[6:8])


print("-------------------")
print("Question 3 ) The data set represents a plant, and has 3 categories of each type of plant. We\n have 150 total samples, 50 of each type. The plants have 4 features all of which are continuous.\n All features are measured in cm which means that feature stretch will most likely not be a\n problem we encounter. The labels are categorical ( 3 specific categories). Categorical labels,\n similar measurements, continuous features, and low dimensionality makes this data set a good\n choice for kNN. ")
print("Question 4 ) When running my kNN algorithm on the data set, I split it in to 70% train 10%\n validate and 20% test. I also had to shuffle the data since it may have been imported in a sorted\n order, causing issues and bias within the model. Since I randomly shuffled the data points the\n results may vary slightly from iteration to iteration if the seed is randmoized. The results are as\n follows. ")
print("Iris F1 Scores using Euclidian Distance")
print("Iris F1 Scores using (Weighted, Unweighted) : ", iris_f1[0:2]) 
print("Iris Precision Scores (Weighted, Unweighted) : ", wine_f1[2:4])
print("Iris Recall Scores (Weighted, Unweighted) : ", wine_f1[4:6])
print("Iris Accuracy Scores (Weighted, Unweighted) : ", wine_f1[6:8])
print("Question 5 ) In my experiment my values did not change based on my distance function. When the data is\n not stretched, and outliers are not as harsh it makes sense that the distance functions don't\n have any difference. The main difference in the distances is the euclidian punishes outliers more\n harshly than manhattan distance does. If our K is reasonably low and the data isn't very noisy it\n is very plausible that the small changes in distances do not have great enough effect to alter the\n predictions of neighbors, therefore resulting in similar outputs. ")