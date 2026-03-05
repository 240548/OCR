from splitting_data import split_data, get_image_files
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Activation, BatchNormalization, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler
import tensorflow as tf

def setup_model(input_shape=(28, 28)):
    """
    funkcia slúži na vytvorenie modelu neurónovej siete
    :parametre
        input_shape: rozmery požadovaných dát
    :return
        model: postavený model
    """

    # Vytvorenie perceptronovskej siete, definícia modelu, postupne sa pridávajú vrstvy
    model = Sequential()

    # plochá vrstva pre vstupné dáta (predpokladáme, že obrázky sú 28x28 pixelov), transformácia do 1D vektoru
    model.add(Flatten(input_shape=input_shape))
    # plne prepojená vrstva so 64 neurónmi a aktivačnou funkciou ReLU
    model.add(Dense(64, activation='relu'))
    # vrstva vypustenia s vypúšťacím krokom 0.2 (20% neurónov bude neaktívnych/vynechaných počas trénovania)
    model.add(Dropout(0.2))
    # plne prepojená vrstva so 16 neurónmi a aktivačnou funkciou ReLU
    model.add(Dense(16, activation='relu'))
    # výstupná vrstva s počtom neurónov rovným počtu tried (čísiel), každému vstupnému objektu priradí pravdepodobnosť zaradenia do každej triedy
    model.add(Dense(10, activation='softmax'))  # predpokladáme, že máme 10 tried (čísiel 0-9)
    # kompilácia modelu
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=['accuracy'])
    # vypísanie stavby modelu
    model.summary()

    return model

def lr_schedule(epoch):
    """
    funkcia, ktorá optimalizuje učebný krok jeho exponenciálnym zmenšovaním v závislosti od čísla epochy
    :parametre
        epoch: číslo aktuálnej epochy
    :return
        initial_lr: počiatočný učebný krok, pokiaľ je splnená podmienka počtu epoch
        initial_lr exponenciálne zmenšený podľa čísla epochy
    """
    # počiatočný učebný krok
    initial_lr = 0.0002
    if epoch < 10:
        return initial_lr
    else:
        return initial_lr * tf.math.exp(0.1 * (10 - epoch)) # exponenciálne znižovanie učiaceho kroku v závislosti od čisla epochy


def train_model(model, x_train, y_train, x_val, y_val, to_save=True, file_name='digit_model.h5'):
    """
    funkcia slúži na trénovanie modelu pomocou vstupných dát
    :parametre
        model: model perceptronovskej siete
        x_train, y_train, x_val, y_val: trénovacie a validačné dáta
        to_save: uloženie modelu do súboru
        file_name: názov súboru, do ktorého sa model uloží
    """

    # prevedenie y dát z typu "str" na vektor zaradenia do každej triedy pre následné porovnanie
    y_train_encoded = to_categorical(y_train, num_classes=10)
    y_val_encoded = to_categorical(y_val, num_classes=10)

    # optimalizácia počtu epoch
    early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    # meniaci sa učebný krok
    lr_scheduler = LearningRateScheduler(lr_schedule)

    # trénovanie modelu
    history = model.fit(x_train, y_train_encoded, epochs=1000, validation_data=(x_val, y_val_encoded), callbacks=[early_stopping, lr_scheduler])

    # uloženie modelu
    if to_save:
        model.save(file_name)

    return history

def trained_model(model, x_train, y_train, to_save=True, file_name='digit_trained_model.h5', to_plot=True):
    """
        funkcia slúži na natrénovanie modelu už stabilného pri testovaní dát
        :parametre
            model: model perceptronovskej siete
            x_train, y_train, x_val, y_val: trénovacie a validačné dáta
            to_save: uloženie modelu do súboru
            file_name: názov súboru, do ktorého sa model uloží
            to_plot: vykreslenie trénovania modelu
        """
    # prevedenie y dát z typu "str" na "int" pre následné porovnanie
    y_train_encoded = to_categorical(y_train, num_classes=10)

    # optimalizácia učiaceho kroku
    lr_scheduler = LearningRateScheduler(lr_schedule)

    # trénovanie modelu
    history = model.fit(x_train, y_train_encoded, epochs = 60, callbacks = [lr_scheduler])

    # uloženie modelu
    if to_save:
        model.save(file_name)

    if to_plot:
        # vykreslenie vývoja chyby (loss)
        plt.plot(history.history['loss'], label='Train MSE')
        plt.xlabel('Epoch')
        plt.ylabel('MSE')
        plt.legend()
        plt.show()

        # vykreslenie vývoja presnosti (accuracy)
        plt.plot(history.history['accuracy'], label='Train Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.show()

    return history

def evaluate_model_and_plot(model, history, x_test, y_test, to_plot=True):
    """
    funkcia slúži na overenie natrénovaného modelu na testovacích dátach a vykreslenie trénovania
    :parametre
        model: natrénovaný model
        history: trénovanie modelu
        x_test, y_test: testovacie dáta
        to_plot: vykreslenie trénovania modelu
    """
    # prevedenie y dát z typu "str" na vektor zaradenia do každej triedy pre následné porovnanie
    y_test_encoded = to_categorical(y_test, num_classes=10)

    # hodnotenie modelu na testovacej sade
    test_loss, test_acc = model.evaluate(x_test, y_test_encoded)

    # vypísanie presnosti a chyby na testovacích dátach
    print(f'Accuracy on test data: {test_acc}, loss function value on test data: {test_loss}')

    if to_plot:
        # vykreslenie vývoja chyby (loss)
        plt.plot(history.history['loss'], label='Train MSE')
        plt.plot(history.history['val_loss'], label='Validation MSE')
        plt.xlabel('Epoch')
        plt.ylabel('MSE')
        plt.legend()
        plt.show()

        # vykreslenie vývoja presnosti (accuracy)
        plt.plot(history.history['accuracy'], label='Train Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.show()

    return test_loss, test_acc

if __name__ == "__main__":
    # spustenie trénovania modelu
    stable = True
    directory_path = "C:/temp/projekt/trainDataOCR/trainData/"
    image_files = get_image_files(directory_path)
    model = setup_model()

    if stable:
        # pokiaľ je model stabilný na testovacích dátach, môže sa použiť na všetkých dátach ako trénovacích
        x_train, y_train= split_data(stable, image_files)
        history = trained_model(model, x_train, y_train)
    else:
        # pokiaľ model nie je stabilný, prebieha testovanie; lepšie použiť túto možnosť pre zamedzenie preučenia modelu
        x_train, y_train, x_val, y_val, x_test, y_test = split_data(stable, image_files)
        history = train_model(model, x_train, y_train, x_val, y_val)
        evaluate_model_and_plot(model, history, x_test, y_test)




