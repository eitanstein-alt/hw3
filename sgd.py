#################################
# Your name:Eitan Stein
#################################


import numpy as np
import numpy.random
import random
from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
import sklearn.preprocessing

"""
Please use the provided function signature for the SGD implementation.
Feel free to add functions and other code, and submit this file with the name sgd.py
"""


def helper():
    mnist = fetch_openml('mnist_784', as_frame=False, parser='liac-arff')
    data = mnist['data']
    labels = mnist['target']

    neg, pos = "0", "8"
    train_idx = numpy.random.RandomState(0).permutation(np.where((labels[:60000] == neg) | (labels[:60000] == pos))[0])
    test_idx = numpy.random.RandomState(0).permutation(np.where((labels[60000:] == neg) | (labels[60000:] == pos))[0])

    train_data_unscaled = data[train_idx[:6000], :].astype(float)
    train_labels = (labels[train_idx[:6000]] == pos) * 2 - 1

    validation_data_unscaled = data[train_idx[6000:], :].astype(float)
    validation_labels = (labels[train_idx[6000:]] == pos) * 2 - 1

    test_data_unscaled = data[60000 + test_idx, :].astype(float)
    test_labels = (labels[60000 + test_idx] == pos) * 2 - 1

    # Preprocessing
    train_data = sklearn.preprocessing.scale(train_data_unscaled, axis=0, with_std=False)
    validation_data = sklearn.preprocessing.scale(validation_data_unscaled, axis=0, with_std=False)
    test_data = sklearn.preprocessing.scale(test_data_unscaled, axis=0, with_std=False)
    return train_data, train_labels, validation_data, validation_labels, test_data, test_labels

def need(x,y,wt):
    sum = np.dot(x,wt)
    if(y*sum < 1):
        return True
    return False


def SGD_hinge(data, labels, C, eta_0, T):
    """
    Implements SGD for hinge loss.
    """
    n,d = data.shape
    w1  = np.zeros(d)
    for i in range (1,T+1):
        eta = eta_0 /i
        rand = random.randint(0,n-1)
        if(need(data[rand],labels[rand],w1)):
            w1 = (1-eta)*w1 + eta *C*labels[rand]*data[rand]
        else:
            w1 = (1-eta)*w1 
    # TODO: Implement me
    return w1




#################################

# Place for additional code
def checkvalid(validation_data, validation_labels,w):
    n = len(validation_data)
    sum =0
    for i in range(n):
        if(validation_labels[i] *np.dot(validation_data[i],w)  > 1):
            sum +=1
    if(n == 0):
        return 0
    return sum/n
def a():
    train_data, train_labels, validation_data, validation_labels, test_data, test_labels = helper()
    T =1000
    C =1
    eta = 1e-5
    etas = [eta]
    avragemistake = [0]
    for i in range(0,11):
        if(i != 0):
            avragemistake += [0]
            etas += [eta]
        for j in range(0,10):
            w = SGD_hinge(train_data,train_labels,C,eta,T)
            avragemistake[i] += checkvalid(validation_data,validation_labels,w)
        avragemistake[i] /=10
        eta *=10
    plt.figure()
    plt.plot(etas, avragemistake, marker='o')
    plt.xscale('log')
    plt.xlabel('eta_0')
    plt.ylabel('Average Validation Accuracy')
    plt.title('Validation Accuracy on eta_0 C=1 T=1000')
    plt.grid(True)
    plt.show()
if __name__ == "__main__":
    a()

#################################

