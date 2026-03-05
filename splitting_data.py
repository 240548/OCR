import os
from sklearn.model_selection import train_test_split
import csv
from DataPreprocessing import DataPreprocessing
import numpy as np


def get_image_files(directory):
    """
    funkcia na získanie zoznamu všetkých obrázkov z danej zložky
    :parameter directory:
        cesta k zložke, z ktorej vyberáme testovacie aj trénovacie dáta
    :return image_files
        zoznam s cestami ku všetkým obrázkom v danej zložke
    """

    # vytvorenie zoznamu všetkých obrázkových súborov zo zložky
    image_files = [f for f in os.listdir(directory) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]
    # pridanie celej cesty k samotným názvom
    image_files = [os.path.join(directory, f) for f in image_files]
    return image_files


def read_labels_from_csv(csv_file_path, label_column_index):
    """
    funkcia slúži na vytvorenie zoznamu príslušných čísiel k obrázkom zo súboru references.csv
    :parametre
        csv_file_path: cesta k referenčnému súboru
        label_column_index: index stĺpca, z ktorého chceme čísla získať
    :return
        labels: zoznam s odpovedajúcimi číslami k obrázkom v podobe stringov
    """

    labels = []
    # otvorenie súboru a načítanie hodnôt v príslušnom stĺpci
    with open(csv_file_path, 'r') as file:
        csv_reader = csv.reader(file)
        for row in csv_reader:
            # pridanie čísla do výsledného zoznamu
            labels.append(row[label_column_index])
    return labels

def split_data(stable, image_files, csv_file_path="C:/temp/projekt/trainDataOCR/trainData/references_new.csv"):
    """
    funkcia slúži na rozdelenie dát na trénovacie, testovacie a validačné
    :parametre
        image_files: zoznam názvov obrázkov
        csv_file_path: cesta k csv súboru, z ktorého sa načítajú príslušné labely
    :return
        xtrain, ytrain, xval, yval, xtest, ytest: trénovacie, validačné a testovacie dáta vo formáte numpy array
    """

    # vytvorenie zoznamu x dát
    Xdata = []
    for i in range(len(image_files)):
        # pridanie každého spreprocesovaného obrázka do zoznamu x dát
        #img = cv2.imread(image_files[i])
        prepr = DataPreprocessing(image_files[i]) #img
        Xdata.append(prepr)
    # prevedenie zoznamu na maticu x dát
    Xdata = np.array(Xdata)

    # vytvorenie zoznamu s odpovedajúcimi číslicami
    label_column_index = 1
    labels = read_labels_from_csv(csv_file_path, label_column_index)[1:]
    labels = [label if label != "10" else "0" for label in labels]

    # rozdelenie dát na testovacie+validačné a trénovacie
    x_train, x_temp, y_train, y_temp = train_test_split(Xdata, labels, test_size=0.2, random_state=42)
    # rozdelenie na množiny na validačné a testovacie dáta
    x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.5, random_state=42)

    # prevedenie dát do formátu numpy array
    if stable:
        # ak je model na testovacích dátach stabilný, použijeme všetky dáta ako trénovacie
        return np.array(Xdata), np.array(labels)
    else:
        # model trénujeme na trénovacích aj validačných dátach a testujeme
        return np.array(x_train), np.array(y_train), np.array(x_val), np.array(y_val), np.array(x_test), np.array(y_test)











