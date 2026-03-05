# -*- coding: utf-8 -*-
"""
Created on Wed Oct  5 14:03:17 2022

@author: xredin00
"""
import numpy as np
import sys
from tensorflow.keras.models import load_model

def MyModel(data):

#     Funkce slouzi k implementaci nauceneho modelu. Vas model bude ulozen v samostatne promenne a se spustenim se aplikuje
#     na vstupni data. Tedy, model se nebude pri kazdem spousteni znovu ucit. Ostatni kod, kterym doslo k nauceni modelu,
#     take odevzdejte v ramci projektu.

#Vstup:             data:           vstupni data reprezentujici 1
#                                   objekt (1 pacienta, 1 obrazek, apod.). 

#Vystup:            output:         zarazeni objektu do tridy
    try:
        # načítanie modelu zo súboru
        #net = load_model('digit_model.h5')
        net = load_model('digit_trained_model.h5')  #model natrénovaný iba na trénovacích dátach
        # rozšírenie dimenzií na odpovedajúci formát
        img_array = np.expand_dims(data, axis=0)
        # aplikácia modelu na daný vstup
        output = net.predict(img_array)
        # klasifikácia k triede s najvyššou mierou príslušnosti
        predicted_class = np.argmax(output)
        return predicted_class
    except IOError:
        print('Model not found, first use the model training to fix this issue', file=sys.stderr)
        return None
