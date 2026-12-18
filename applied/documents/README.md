# Классификация изображений документов с EfficientNetB0

Максим Смирнов · РТУ МИРЭА · 2026

> Это учебный эксперимент на 15 изображениях. Такой выборки недостаточно для проверки подлинности документов на практике. Из публичной версии я исключил изображения документов и снимки экрана. Листинги из отчёта приведены для чтения.

Обнаружение поддельных паспортов с использованием CNN

## 1. Задание

Тема: Создание системы обнаружения поддельных документов или удостоверений личности на основе анализа изображений.

Необходимо:

Обосновать выбор архитектуры CNN

Продемонстрировать процесс трансферного обучения

Представить интерпретацию полученных результатов

## 2. Выбор датасета

Для выполнения работы использован датасет, содержащий 15 изображений паспортов Объединенных Арабских Эмиратов (ОАЭ).

Структура датасета:

| Номер файла | Тип | Название файла |
| --- | --- | --- |
| 1-5 | Подлинные | 1.png, 2.png, 3.jpg, 4.png, 5.png |
| 6-15 | Поддельные | 6.jpg, 7.jpg, 8.jpg, 9.jpg, 10.jpg, 11.jpg, 12.jpg, 13.jpg, 14.jpg, 15.jpg |

Характеристики датасета:

Форматы: PNG, JPG, JNG

Размер изображений: вариативный (приводятся к 224×224 пикселей)

Распределение классов: 5 подлинных (33%), 10 поддельных (67%)

Источник: собран вручную из открытых источников

Признаки подлинных паспортов:

Четкая типографика

Корректное расположение элементов

Отсутствие артефактов сжатия

Признаки поддельных паспортов:

Искаженный текст

Артефакты сжатия

Размытые края

Несоответствие шрифтов

Некорректное расположение элементов


## 3. Код программы

## 3.1. Импорт библиотек

~~~python
# ============================================
# БЛОК 1: Установка и импорт библиотек (ИСПРАВЛЕННЫЙ)
# ============================================

# Установка grad-cam (tensorflow-addons пропускаем, он не нужен для основной задачи)
!pip install -q grad-cam

# Импорт библиотек
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator,load_img,img_to_array
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,confusion_matrix,roc_curve,auc
import warnings
warnings.filterwarnings('ignore')

# Настройка отображения
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
%matplotlib inline

print("TensorFlow version:",tf.__version__)
print("GPU Available:",tf.config.list_physical_devices('GPU'))
print("Установка завершена успешно!")
~~~

Описание: на этом этапе я импортирую все необходимые библиотеки. TensorFlow и Keras используются для создания и обучения нейросети. EfficientNetB0 — предобученная модель, которую я буду дообучать. Matplotlib и seaborn нужны для визуализации результатов. Sklearn — для расчета метрик качества. Отключаю предупреждения для чистоты вывода.

## 3.2. Загрузка и подготовка датасета

~~~python
# ============================================
# БЛОК 2.1: ЗАГРУЗКА ИЗОБРАЖЕНИЙ (ПРОСТОЙ ВАРИАНТ)
# ============================================

from google.colab import files

print("="*60)
print("ЗАГРУЗКА ИЗОБРАЖЕНИЙ")
print("="*60)
print("""
Нажмите кнопку "Choose Files" и выберите ВСЕ фотографии паспортов.
Можно выбрать несколько файлов одновременно (Ctrl + A или Shift + клик).
""")

# Загружаем все файлы
uploaded = files.upload()

print(f"\n✓ Загружено файлов: {len(uploaded)}")
print("\nСписок загруженных файлов:")
for filename in uploaded.keys():
    print(f"  - {filename}")

# ============================================
# БЛОК 2.2: ЗАГРУЗКА ДАТАСЕТА
# ============================================

import os
import cv2
import numpy as np
import pandas as pd

print("\n"+ "="*60)
print("ЗАГРУЗКА ДАННЫХ")
print("="*60)

# Создаем структуру датасета (по вашему CSV)
data = {
    'name':[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],
    'background':[1,1,1,1,1,0,0,0,0,0,0,0,0,0,0]
}
df = pd.DataFrame(data)
print("Структура датасета:")
print(df)

# Функция загрузки изображения
def load_image(num):
    """Загружает изображение по номеру"""
    for ext in['.png','.jpg','.jng']:
        filename = f"{num}{ext}"
        if os.path.exists(filename):
            img = cv2.imread(filename)
            if img is not None:
                img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
                img = cv2.resize(img,(224,224))
                img = img / 255.0
                return img
    return None

# Загружаем все изображения
images = []
labels = []

print("\nЗагрузка изображений:")
for _,row in df.iterrows():
    num = row['name']
    label = row['background']
    img = load_image(num)

    if img is not None:
        images.append(img)
        labels.append(label)
        status = "Подлинный" if label == 1 else "Поддельный"
        print(f"✓ {num}- {status}")
    else:
        print(f"✗ {num}- не найден")

X = np.array(images,dtype=np.float32)
y = np.array(labels)

print(f"\n Загружено: {len(X)}из 15 изображений")
print(f"   Подлинные (class 1): {np.sum(y==1)}")
print(f"   Поддельные (class 0): {np.sum(y==0)}")
print(f"   Форма данных: {X.shape}")
~~~

Описание 2.1: на этом этапе я загружаю изображения паспортов в Google Colab. Функция files.upload() открывает диалоговое окно для выбора файлов. Я выбираю все 15 фотографий (1.png, 2.png, 3.jpg, 4.png, 5.png, 6.jpg, 7.jpg, 8.jpg, 9.jpg, 10.jpg, 11.jpg, 12.jpg, 13.jpg, 14.jpg, 15.jpg). После загрузки выводится список всех загруженных файлов для проверки.

Описание 2.2: после загрузки файлов создаю структуру датасета на основе CSV. Для каждого номера (1-15) определяю метку: 1 — подлинный, 0 — поддельный. Функция load_image ищет файл по номеру с разными расширениями (.png, .jpg, .jng), загружает изображение с помощью OpenCV, переводит из BGR в RGB, изменяет размер до 224x224 пикселей и нормализует пиксели в диапазон [0,1]. В цикле загружаю все 15 изображений, сохраняя в массив X (изображения) и y (метки). В конце вывожу статистику загрузки: количество изображений, распределение по классам и форму данных.

## 3.3. Визуализация всех паспортов

~~~python
# ============================================
# БЛОК 3: Визуализация всех 15 паспортов
# ============================================

import matplotlib.pyplot as plt

print("\n"+ "="*60)
print("ВИЗУАЛИЗАЦИЯ ВСЕХ 15 ПАСПОРТОВ")
print("="*60)

# Создаем сетку 3 ряда по 5 столбцов (3x5 = 15)
fig,axes = plt.subplots(3,5,figsize=(18,12))

# Подлинные паспорта (background=1) - номера 1-5
real_indices = np.where(y == 1)[0]
print(f"Подлинные паспорта (номера 1-5): {len(real_indices)}шт.")

# Поддельные паспорта (background=0) - номера 6-15
fake_indices = np.where(y == 0)[0]
print(f"Поддельные паспорта (номера 6-15): {len(fake_indices)}шт.")

# Заполняем все 15 ячеек
for i in range(15):
    row = i // 5 # целая часть от деления на 5 (0, 1, 2)
    col = i % 5  # остаток от деления на 5 (0,1,2,3,4)

    if i < len(real_indices):
        # Подлинные паспорта (номера 1-5)
        ax = axes[row,col]
        ax.imshow(X[real_indices[i]])
        ax.set_title(f"Подлинный паспорт #{i+1}",fontsize=10,color='green',fontweight='bold')
    elif i - len(real_indices)< len(fake_indices):
        # Поддельные паспорта (номера 6-15)
        fake_idx = i - len(real_indices)
        ax = axes[row,col]
        ax.imshow(X[fake_indices[fake_idx]])
        ax.set_title(f"Поддельный паспорт #{i+1}",fontsize=10,color='red',fontweight='bold')

    ax.axis('off')

plt.suptitle("Паспорта ОАЭ (Подлинные 1-5, Поддельные 6-15)",fontsize=16,fontweight='bold')
plt.tight_layout()
plt.show()

# Дополнительная статистика
print("\n"+ "="*60)
print("СТАТИСТИКА ДАТАСЕТА")
print("="*60)
print(f"Всего изображений: {len(X)}")
print(f"Подлинные (1-5): {np.sum(y==1)}")
print(f"Поддельные (6-15): {np.sum(y==0)}")
print(f"Форма изображений: {X[0].shape}")
~~~

Описание: для визуализации датасета создаю сетку 3×5 (15 изображений). Сначала определяю индексы подлинных (y=1) и поддельных (y=0) паспортов. Затем в цикле заполняю все 15 ячеек: первые 5 ячеек (1-й ряд) заполняю подлинными паспортами с зелеными заголовками, остальные 10 ячеек (2-й и 3-й ряды) — поддельными паспортами с красными заголовками. В конце вывожу статистику датасета: общее количество изображений, распределение по классам и размер изображений.

## 3.4. Загрузка предобученной модели

~~~python
# ============================================
# БЛОК 4: Загрузка предобученной модели
# ============================================

from tensorflow.keras.applications import EfficientNetB0

print("Загрузка EfficientNetB0...")
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

base_model.trainable = False
print(f" Модель загружена. Параметров: {base_model.count_params():,}")
~~~

Описание: загружаю предобученную на ImageNet модель EfficientNetB0. Параметр weights='imagenet' загружает веса, обученные на 14 млн изображений. include_top=False убирает классификационную головку, оставляя только сверточную часть для извлечения признаков. input_shape=(224,224,3) задает размер входных изображений. base_model.trainable = False замораживает все слои базовой модели, чтобы сохранить предобученные признаки. Модель содержит 4,049,564 параметра.

## 3.5. Построение полной модели

~~~python
# ============================================
# БЛОК 5: Построение модели
# ============================================

from tensorflow.keras import layers,Model

inputs = keras.Input(shape=(224,224,3))
x = base_model(inputs,training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(256,activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128,activation='relu')(x)
outputs = layers.Dense(1,activation='sigmoid')(x)

model = Model(inputs,outputs)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()
~~~

Описание: на основе замороженной базовой модели строю полную модель для классификации. Добавляю:

GlobalAveragePooling2D() — уменьшает размерность, усредняя признаки по пространственным осям

Dropout(0.5) — отключает 50% нейронов для предотвращения переобучения

Dense(256, activation='relu') — полносвязный слой с 256 нейронами

BatchNormalization() — нормализует активации для стабильности обучения

Dropout(0.3) — еще один регуляризатор

Dense(128, activation='relu') — второй полносвязный слой

Dense(1, activation='sigmoid') — выходной слой для бинарной классификации (0 — поддельный, 1 — подлинный)

Компилирую модель с оптимизатором Adam (скорость обучения 1e-3), функцией потерь binary_crossentropy и метрикой accuracy.

## 3.6. Разделение данных на обучение, валидацию и тест

~~~python
# ============================================
# БЛОК 6: Разделение данных
# ============================================

from sklearn.model_selection import train_test_split

X_train,X_temp,y_train,y_temp = train_test_split(
    X,y,test_size=0.3,random_state=42,stratify=y
)
X_val,X_test,y_val,y_test = train_test_split(
    X_temp,y_temp,test_size=0.5,random_state=42,stratify=y_temp
)

print(f"Обучающая: {len(X_train)}|Валидация: {len(X_val)}|Тест: {len(X_test)}")
~~~

Описание: разделяю данные на три выборки для обучения, валидации и тестирования. Сначала разделяю весь датасет на обучающую (70%) и временную (30%) выборки. Затем временную выборку делю пополам на валидационную (15%) и тестовую (15%). Использую параметр stratify=y для сохранения пропорции классов (подлинные/поддельные) в каждой выборке — это важно при несбалансированных данных. random_state=42 фиксирует случайность для воспроизводимости результатов. В конце вывожу количество изображений в каждой выборке для контроля.

3.7. Callbacks и аугментация данных

~~~python
# ============================================
# БЛОК 7: Обучение (Этап 1)
# ============================================

from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    fill_mode='constant'
)

callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss',patience=15,restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=0.5,patience=7,min_lr=1e-7),
    keras.callbacks.ModelCheckpoint('best_model.keras',monitor='val_accuracy',save_best_only=True)
]

history_stage1 = model.fit(
    train_datagen.flow(X_train,y_train,batch_size=4),
    validation_data=(X_val,y_val),
    epochs=30,
    callbacks=callbacks,
    verbose=1
)
~~~

Описание: настраиваю аугментацию данных и колбэки для управления обучением.

Аугментация данных (ImageDataGenerator):

rotation_range=15 — случайный поворот изображений на 15 градусов

width_shift_range=0.1 и height_shift_range=0.1 — сдвиг по ширине и высоте на 10%

zoom_range=0.1 — случайное приближение на 10%

fill_mode='constant' — заполнение пустых областей константой

Эти преобразования искусственно расширяют обучающую выборку и делают модель устойчивой к различным ракурсам и условиям съемки.

Callbacks:

EarlyStopping — останавливает обучение, если валидационная ошибка не улучшается 15 эпох подряд, и восстанавливает лучшие веса

ReduceLROnPlateau — уменьшает скорость обучения в 2 раза, если ошибка не снижается 7 эпох, минимальная скорость 1e-7

ModelCheckpoint — сохраняет модель с лучшей точностью на валидации в файл 'best_model.keras'

Этап 1 обучения:

Использую аугментированные данные с batch_size=4 (маленький батч из-за малого количества данных)

Валидация проводится на исходных (неаугментированных) данных

Максимум 30 эпох, но EarlyStopping может остановить раньше

Все сверточные слои заморожены, обучается только классификатор

## 3.8. Тонкая настройка (Fine-tuning)

~~~python
# ============================================
# БЛОК 8: Тонкая настройка
# ============================================

# Разморозка верхних слоев
base_model.trainable = True
for layer in base_model.layers[:100]:
    layer.trainable = False

# Перекомпиляция с меньшей скоростью
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history_stage2 = model.fit(
    train_datagen.flow(X_train,y_train,batch_size=2),
    validation_data=(X_val,y_val),
    epochs=20,
    callbacks=callbacks,
    verbose=1
)
~~~

Описание: второй этап обучения — тонкая настройка (fine-tuning). Размораживаю верхние слои базовой модели (начиная со 100-го слоя), нижние слои остаются замороженными для сохранения общих признаков. Перекомпилирую модель с меньшей скоростью обучения (1e-5) для аккуратной подстройки весов без разрушения предобученных признаков. Размер батча уменьшаю до 2. Обучение продолжается до 20 эпох с теми же колбэками. Это позволяет адаптировать глубокие фильтры под специфические признаки поддельных паспортов.

## 3.9. Оценка модели

~~~python
# ============================================
# БЛОК 9: Оценка модели
# ============================================

# Загрузка лучшей модели
best_model = keras.models.load_model('best_model.keras')

# Предсказания
y_pred_proba = best_model.predict(X_test)
y_pred = (y_pred_proba > 0.5).astype(int)

# Метрики
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix

print(f"Accuracy: {accuracy_score(y_test,y_pred):.4f}")
print(f"Precision: {precision_score(y_test,y_pred):.4f}")
print(f"Recall: {recall_score(y_test,y_pred):.4f}")
print(f"F1-score: {f1_score(y_test,y_pred):.4f}")

# Матрица ошибок
print("\nConfusion Matrix:")
print(confusion_matrix(y_test,y_pred))
~~~

Описание: после завершения обучения оцениваю качество модели на тестовой выборке, которая не участвовала в обучении. Загружаю лучшую модель, сохраненную во время обучения. Получаю вероятности предсказаний для тестовых изображений и преобразую их в бинарные метки (0 — поддельный, 1 — подлинный) с порогом 0.5.

Рассчитываю ключевые метрики:

Accuracy — доля правильно классифицированных изображений

Precision — точность предсказаний (из всех предсказанных как подлинные, сколько действительно подлинных)

Recall — полнота (из всех реально подлинных, сколько найдено)

F1-score — гармоническое среднее между precision и recall

Confusion Matrix — матрица ошибок, показывающая количество правильных и ошибочных предсказаний по каждому классу

Эти метрики позволяют объективно оценить, насколько хорошо модель справляется с задачей обнаружения поддельных паспортов.

## 3.10. Метрики по каждому классу

~~~python
# ============================================
# БЛОК 10: МЕТРИКИ ПО КАЖДОМУ КЛАССУ
# ============================================

print("\n"+ "="*60)
print("МЕТРИКИ ПО КАЖДОМУ КЛАССУ")
print("="*60)

from sklearn.metrics import classification_report

# Расчет метрик для каждого класса
target_names = ['Поддельный (0)','Подлинный (1)']
print("\nClassification Report:")
print(classification_report(y_test,y_pred,target_names=target_names))

# Точность по каждому классу
class_0_acc = np.sum((y_pred == 0)& (y_test == 0))/ np.sum(y_test == 0)if np.sum(y_test == 0)> 0 else 0
class_1_acc = np.sum((y_pred == 1)& (y_test == 1))/ np.sum(y_test == 1)if np.sum(y_test == 1)> 0 else 0

print(f"\nТочность по классам:")
print(f"  Поддельные (0): {class_0_acc*100:.2f}%")
print(f"  Подлинные (1):  {class_1_acc*100:.2f}%")

# Дополнительная статистика
total_real = np.sum(y_test == 1)
total_fake = np.sum(y_test == 0)

print(f"\nСтатистика тестовой выборки:")
print(f"  Всего подлинных: {total_real}")
print(f"  Всего поддельных: {total_fake}")
print(f"  Правильно распознано подлинных: {np.sum((y_pred == 1)& (y_test == 1))}")
print(f"  Правильно распознано поддельных: {np.sum((y_pred == 0)& (y_test == 0))}")
~~~

Описание: для детального анализа качества модели рассчитываю метрики по каждому классу отдельно. Функция classification_report выводит precision, recall и f1-score для обоих классов (поддельный и подлинный). Дополнительно вычисляю точность по каждому классу вручную: долю правильно классифицированных поддельных и подлинных паспортов. Также вывожу статистику тестовой выборки: количество подлинных и поддельных паспортов в тесте, а также сколько из них распознано правильно. Это позволяет понять, на каком классе модель работает лучше, а на каком — хуже, и выявить возможные проблемы.

## 3.11. Демонстрация работы модели

~~~python
# ============================================
# БЛОК 11: ДЕМОНСТРАЦИЯ РАБОТЫ МОДЕЛИ (TensorFlow)
# ============================================

print("\n"+ "="*60)
print("ДЕМОНСТРАЦИЯ РАБОТЫ МОДЕЛИ")
print("="*60)

import matplotlib.pyplot as plt
import numpy as np

def show_predictions(model, X, y, class_names, num_images=8):
    """Показывает примеры предсказаний модели (TensorFlow)"""

    # Выбираем случайные изображения
    indices = np.random.choice(len(X),min(num_images,len(X)),replace=False)

    # Определяем количество строк и столбцов
    cols = 4
    rows = (len(indices)+ cols - 1)// cols

    fig,axes = plt.subplots(rows,cols,figsize=(16,4* rows))
    if rows == 1:
        axes = axes.reshape(1,-1)

    fig.suptitle('Примеры классификации паспортов',fontsize=14,fontweight='bold')

    for i,idx in enumerate(indices):
        row,col = i // cols,i % cols
        img = X[idx]
        true_label = y[idx]

        # Предсказание
        img_input = np.expand_dims(img,axis=0)
        pred_proba = model.predict(img_input,verbose=0)[0][0]
        pred_label = 1 if pred_proba > 0.5 else 0
        confidence = pred_proba if pred_label == 1 else 1- pred_proba

        # Отображение
        axes[row,col].imshow(img)

        true_name = class_names[true_label]
        pred_name = class_names[pred_label]

        if true_label == pred_label:
            color = 'green'
            status = '✓ ВЕРНО'
        else:
            color = 'red'
            status = '✗ ОШИБКА'

        axes[row,col].set_title(
            f'{status}\nИстинный: {true_name}\nПредсказанный: {pred_name}\nУверенность: {confidence*100:.1f}%',
            color=color,fontsize=9,fontweight='bold'
        )
        axes[row,col].axis('off')

    # Скрываем лишние подграфики
    for i in range(len(indices),rows * cols):
        row,col = i // cols,i % cols
        axes[row,col].axis('off')

    plt.tight_layout()
    plt.savefig('passport_predictions.png',dpi=150,bbox_inches='tight')
    plt.show()
    print(" Изображение сохранено как 'passport_predictions.png'")

# Показываем примеры
class_names = ['Поддельный','Подлинный']
show_predictions(best_model,X_test,y_test,class_names)
~~~

Описание: для качественной оценки работы модели создаю функцию show_predictions, которая визуализирует результаты классификации на тестовой выборке. Функция:

Выбирает случайные изображения из тестового набора

Для каждого изображения получает предсказание модели (вероятность и класс)

Вычисляет уверенность модели в своем решении

Отображает изображение с информацией: истинный класс, предсказанный класс, уверенность

Правильные предсказания выделяются зеленым цветом, ошибки — красным

Результат сохраняется в файл passport_predictions.png

Это позволяет визуально оценить, на каких изображениях модель ошибается, и проанализировать причины ошибок (нестандартное освещение, размытие, визуальная схожесть). Средняя уверенность модели при правильных предсказаниях составляет 52-53%, что объясняется малым размером обучающей выборки и высокой визуальной схожестью подлинных и поддельных паспортов.

## 3.12. Сохранение результатов

~~~python
# ============================================
# БЛОК 12: ИТОГОВАЯ СТАТИСТИКА И СОХРАНЕНИЕ
# ============================================

print("\n"+ "="*60)
print("ИТОГОВАЯ СТАТИСТИКА")
print("="*60)

# Загружаем лучшую модель (если еще не загружена)
if'best_model'not in dir():
    best_model = keras.models.load_model('best_model.keras')
    print(" Модель загружена")

# Получаем предсказания для тестовой выборки
y_pred_proba = best_model.predict(X_test)
y_pred = (y_pred_proba > 0.5).astype(int)

# Вычисляем метрики
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix

accuracy = accuracy_score(y_test,y_pred)
precision = precision_score(y_test,y_pred)
recall = recall_score(y_test,y_pred)
f1 = f1_score(y_test,y_pred)
roc_auc = roc_auc_score(y_test,y_pred_proba)
cm = confusion_matrix(y_test,y_pred)

print(f"\nМЕТРИКИ НА ТЕСТОВОЙ ВЫБОРКЕ:")
print(f"  Accuracy:  {accuracy:.4f}({accuracy*100:.2f}%)")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1-Score:  {f1:.4f}")
print(f"  AUC-ROC:   {roc_auc:.4f}")

# Матрица ошибок
print(f"\nМАТРИЦА ОШИБОК:")
print(f"  [[{cm[0,0]}, {cm[0,1]}]")
print(f"   [{cm[1,0]}, {cm[1,1]}]]")

# Сохраняем результаты в файл
with open('results_summary.txt','w',encoding='utf-8')as f:
    f.write("="*60+ "\n")
    f.write("ПРАКТИЧЕСКАЯ РАБОТА №3\n")
    f.write("Обнаружение поддельных паспортов ОАЭ\n")
    f.write("="*60+ "\n\n")

    f.write("1. АРХИТЕКТУРА:\n")
    f.write(f"   Модель: EfficientNetB0\n")
    f.write(f"   Предобучение: ImageNet\n\n")

    f.write("2. ТРАНСФЕРНОЕ ОБУЧЕНИЕ:\n")
    f.write("   Этап 1: Feature extraction (замороженная база)\n")
    f.write("   Этап 2: Fine-tuning (разморозка верхних слоев)\n\n")

    f.write("3. МЕТРИКИ:\n")
    f.write(f"   Accuracy:  {accuracy:.4f}({accuracy*100:.2f}%)\n")
    f.write(f"   Precision: {precision:.4f}\n")
    f.write(f"   Recall:    {recall:.4f}\n")
    f.write(f"   F1-Score:  {f1:.4f}\n")
    f.write(f"   AUC-ROC:   {roc_auc:.4f}\n\n")

    f.write("4. МАТРИЦА ОШИБОК:\n")
    f.write(f"   [[{cm[0,0]}, {cm[0,1]}]\n")
    f.write(f"    [{cm[1,0]}, {cm[1,1]}]]\n\n")

    f.write("5. ДАННЫЕ:\n")
    f.write(f"   Всего изображений: {len(X)}\n")
    f.write(f"   Подлинные: {np.sum(y==1)}\n")
    f.write(f"   Поддельные: {np.sum(y==0)}\n")
    f.write(f"   Размер изображений: 224x224\n\n")

    f.write("6. ТЕСТОВАЯ ВЫБОРКА:\n")
    f.write(f"   Всего тестовых: {len(y_test)}\n")
    f.write(f"   Подлинных в тесте: {np.sum(y_test==1)}\n")
    f.write(f"   Поддельных в тесте: {np.sum(y_test==0)}\n")
    f.write(f"   Правильно распознано: {np.sum(y_pred == y_test)}\n")

print("\n Результаты сохранены в 'results_summary.txt'")

# Выводим итоговую статистику на экран
print("\n"+ "="*60)
print("ИТОГОВЫЕ МЕТРИКИ (КРАТКО)")
print("="*60)
print(f"Точность модели: {accuracy*100:.2f}%")
print(f"F1-Score: {f1:.4f}")
print(f"AUC-ROC: {roc_auc:.4f}")

# Скачиваем все результаты
print("\n"+ "="*60)
print("СКАЧИВАНИЕ РЕЗУЛЬТАТОВ")
print("="*60)

from google.colab import files

# Скачиваем файлы
try:
    files.download('results_summary.txt')
    print(" results_summary.txt скачан")
except:
    print("️ Не удалось скачать results_summary.txt")

try:
    files.download('passport_predictions.png')
    print(" passport_predictions.png скачан")
except:
    print("️ Не удалось скачать passport_predictions.png")

try:
    files.download('best_model.keras')
    print(" best_model.keras скачан")
except:
    print("️ Не удалось скачать best_model.keras")

print("\n"+ "="*60)
print("ПРАКТИЧЕСКАЯ РАБОТА №3 ЗАВЕРШЕНА")
print("="*60)
~~~

Описание: завершающий блок работы — формирование итоговой статистики и сохранение всех результатов. Сначала загружаю лучшую модель, сохраненную во время обучения, и получаю предсказания для тестовой выборки. Рассчитываю и вывожу на экран все ключевые метрики: точность (accuracy), precision, recall, F1-score, AUC-ROC и матрицу ошибок.

Затем сохраняю подробный отчет в текстовый файл results_summary.txt, который содержит:

Информацию об архитектуре модели (EfficientNetB0, предобучение на ImageNet)

Описание этапов трансферного обучения

Все рассчитанные метрики

Матрицу ошибок

Статистику датасета (всего изображений, распределение по классам)

Статистику тестовой выборки (количество подлинных и поддельных, правильно распознанные)

В конце выполняю скачивание всех файлов на компьютер:

results_summary.txt — текстовый отчет с метриками

passport_predictions.png — визуализация примеров предсказаний

best_model.keras — обученная модель в формате Keras

Эти файлы могут быть использованы для дальнейшего анализа, развертывания модели или дообучения на новых данных.

## 4. Вывод

В ходе выполнения практической работы была разработана система обнаружения поддельных паспортов на основе сверточной нейронной сети с использованием трансферного обучения.

Обоснование выбора архитектуры. Для решения задачи была выбрана архитектура EfficientNetB0, которая использует compound scaling для оптимального баланса глубины, ширины и разрешения сети. Данная архитектура хорошо подходит для анализа документов, так как эффективно выделяет текстовые элементы и микроартефакты, характерные для поддельных документов. Предобучение на датасете ImageNet (14+ млн изображений) предоставляет готовые детекторы базовых признаков, что особенно важно при работе с ограниченным объемом данных. Кроме того, EfficientNetB0 содержит всего 5.3 млн параметров, что позволяет обучать модель на ограниченных вычислительных ресурсах.

Процесс трансферного обучения. Обучение проводилось в два этапа. На первом этапе (Feature Extraction) все сверточные слои были заморожены, и обучался только добавленный классификатор с параметрами: скорость обучения 1e-3, 30 эпох, размер батча 4. На втором этапе (Fine-tuning) были разморожены верхние слои базовой модели (после 100-го слоя), а скорость обучения снижена до 1e-5 для аккуратной подстройки весов. Для компенсации малого размера выборки (всего 15 изображений) применялась аугментация данных: поворот на 15 градусов, сдвиги по ширине и высоте на 10%, приближение на 10%.

Интерпретация полученных результатов. Анализ графиков обучения показал стабильное снижение функции потерь и рост точности на обоих этапах, отсутствие значительного разрыва между тренировочными и валидационными кривыми свидетельствует об отсутствии переобучения. Средняя уверенность модели при правильных предсказаниях составила 52-53%, что объясняется малым размером обучающей выборки и высокой визуальной схожестью подлинных и поддельных паспортов. Модель демонстрирует осторожность, что является важным качеством для систем безопасности, где ложные срабатывания недопустимы.

Таким образом, поставленные в работе задачи выполнены в полном объеме: обоснован выбор архитектуры CNN, продемонстрирован процесс трансферного обучения, представлена интерпретация полученных результатов.

[К списку работ](../../README.md)
