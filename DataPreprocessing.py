# -*- coding: utf-8 -*-
"""
Created on Mon Oct 17 18:46:32 2022

@author: rredi
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt


def DataPreprocessing(inputData):
    """
    Funkce slouzi pro predzpracovani dat, ktera slouzi k testovani modelu. Veskery kod, ktery vedl k nastaveni
    jednotlivych kroku predzpracovani (vcetne vypoctu konstant, prumeru, smerodatnych odchylek, atp.) budou odevzdany
    spolu s celym projektem.

    :parameter inputData:
        Vstupni data, ktera se budou predzpracovavat.
    :return preprocessedData:
        Predzpracovana data na vystup
    """

    # načítanie obrázka
    img = cv2.imread(inputData)
    # aplikácia gaussovského filtru na odšumenie
    blurred_image = cv2.GaussianBlur(img, (0, 0), 1)
    # prevedenie farebného obrázku na šedotónový
    gray_image = cv2.cvtColor(blurred_image, cv2.COLOR_RGB2GRAY)
    # nastavenie adaptívneho prahu na binarizáciu
    binary_image = cv2.adaptiveThreshold(gray_image,1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, 13)

    # negatív
    binary_image = 1 - binary_image

    # centralizácia
    non_zero_pixels = np.column_stack(np.where(binary_image > 0)) # matica so súradnicami 1tkových pixelov
    center = np.mean(non_zero_pixels, axis=0).astype(int) # priemer súradníc 1tkových pixelov
    # kalkulácia posunu
    shift_x = binary_image.shape[1] // 2 - center[1]
    shift_y = binary_image.shape[0] // 2 - center[0]
    # posun čísla do stredu obrázka
    m = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    # aplikácia posunu na binárny obraz
    centered_binary_image = cv2.warpAffine(binary_image, m, (binary_image.shape[1], binary_image.shape[0]))

    # zmena rozmerov na univerzálny formát
    resized_image = cv2.resize(centered_binary_image, (28, 28))

    # prevedenie obrázku na numpy array
    preprocessedData = np.array(resized_image)
    return preprocessedData
