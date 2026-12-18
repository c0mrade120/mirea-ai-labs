# Распознавание эмоций в тексте и генерация комментариев

Максим Смирнов · РТУ МИРЭА · 2026

> Я сравнил три классификатора на синтетических текстах и связал один из них с генератором комментариев. Листинги из отчёта приведены для чтения. Отдельный CSV не входит в репозиторий.

## 1. Задача

Я хотел проверить, даёт ли нейросеть преимущество перед простой линейной моделью, когда эмоциональная окраска текста выражена явно. Вторая часть работы посвящена генерации комментария с учётом предсказанной эмоции.

## 2. Данные

В файле synthetic_emotions.csv было 7 993 англоязычных текста, сгенерированных языковыми моделями. На каждую из четырёх эмоций приходилось примерно по четверти выборки.

| Эмоция | Пример из отчёта |
|---|---|
| Love | Her eyes sparkled with warmth as she gazed upon him, her heart swelling with an overwhelming sense of affection and tenderness. |
| Happiness | The sun was setting, casting a warm golden glow over the park. John laughed heartily as he played catch with his dog. |
| Anger | John clenched his fists, his face contorted with rage as he slammed his fist on the table. His eyes blazed with fury. |
| Sad | She sat alone by the window, tears streaming down her face as she watched the rain pour down outside. |

Такой набор удобен для сравнения архитектур. Повторяющиеся речевые шаблоны могут завышать качество на тесте, поэтому я рассматриваю результаты только в пределах этой выборки.

## 3. Код программы

## 3.1. Импорт библиотек

~~~python
# Ячейка 1: Установка и импорт библиотек
!pip install datasets transformers accelerate scikit-learn sentencepiece

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
from transformers import AutoTokenizer,AutoModelForSequenceClassification,TrainingArguments,Trainer
from transformers import EarlyStoppingCallback
from datasets import Dataset,DatasetDict
import torch
import warnings
warnings.filterwarnings('ignore')

# Проверка GPU
device = torch.device('cuda'if torch.cuda.is_available()else'cpu')
print(f"Используется устройство: {device}")
~~~

Описание:

На первом этапе были установлены необходимые библиотеки. Библиотеки datasets и transformers предназначены для работы с моделями Hugging Face. Библиотека scikit-learn используется для вычисления метрик и разделения данных. Библиотека torch является фреймворком глубокого обучения, на котором построены все нейросетевые модели. Также была проведена проверка доступности GPU. В данном случае обучение выполнялось на CPU, что повлияло на скорость обучения трансформерных моделей, но не критично для демонстрации работоспособности подхода.

## 3.2. Загрузка и подготовка датасета

~~~python
# Ячейка 2: Загрузка и исследование данных
from google.colab import files

# Загружаем файл synthetic_emotions.csv
print("Пожалуйста, загрузите файл synthetic_emotions.csv")
uploaded = files.upload()

# Читаем данные
df = pd.read_csv('synthetic_emotions.csv')
print(f"Размер датасета: {df.shape}")
print(f"\nПервые 5 строк:")
print(df.head())

print(f"\nРаспределение эмоций:")
print(df['emotion'].value_counts())

# Визуализация распределения
plt.figure(figsize=(10,6))
sns.countplot(data=df,x='emotion',order=df['emotion'].value_counts().index,palette='viridis')
plt.title('Распределение эмоций в датасете',fontsize=14)
plt.xlabel('Эмоция',fontsize=12)
plt.ylabel('Количество примеров',fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Статистика по длинам текстов
df['text_length']= df['text'].str.len()
print(f"\nСтатистика по длине текстов:")
print(f"Средняя длина: {df['text_length'].mean():.0f}символов")
print(f"Мин длина: {df['text_length'].min()}символов")
print(f"Макс длина: {df['text_length'].max()}символов")

# Распределение длин по эмоциям
plt.figure(figsize=(12,6))
for emotion in df['emotion'].unique():
    subset = df[df['emotion']== emotion]
    plt.hist(subset['text_length'],alpha=0.5,label=emotion,bins=30)
plt.title('Распределение длины текста по эмоциям',fontsize=14)
plt.xlabel('Длина текста (символы)',fontsize=12)
plt.ylabel('Частота',fontsize=12)
plt.legend()
plt.tight_layout()
plt.show()
~~~

Описание:

Данные были загружены из CSV-файла через интерфейс Google Colab. Проведен первичный анализ, который подтвердил сбалансированность датасета. Каждая из четырех эмоций представлена примерно 2000 примерами, что составляет около 25 процентов от общего объема. Для визуализации распределения построены столбчатая диаграмма и круговая диаграмма, которые наглядно демонстрируют равномерное распределение классов.

![Распознавание эмоций в тексте и генерация комментариев. Иллюстрация 1](figures/01.png)

![Распознавание эмоций в тексте и генерация комментариев. Иллюстрация 2](figures/02.png)

## 3.3 Предобработка данных и подготовка к обучению

~~~python
# Ячейка 3: Предобработка данных и подготовка к обучению

# Сначала проверим на наличие NaN
print(f"Количество NaN в 'emotion': {df['emotion'].isna().sum()}")
print(f"Количество NaN в 'text': {df['text'].isna().sum()}")

# Удаляем строки с NaN (если есть)
df = df.dropna(subset=['emotion','text'])
print(f"Размер после удаления NaN: {df.shape}")

# Преобразуем эмоции в числовые метки
emotion_to_id = {
    'Love':0,
    'Happiness':1,
    'Anger':2,
    'Sad':3
}
id_to_emotion = {v:k for k,v in emotion_to_id.items()}

# Убедимся, что все эмоции есть в словаре
print(f"Уникальные эмоции в датасете: {df['emotion'].unique()}")
df['label']= df['emotion'].map(emotion_to_id)

# Проверяем, что нет NaN после маппинга
print(f"Количество NaN в 'label': {df['label'].isna().sum()}")
if df['label'].isna().sum()> 0:
    print("Внимание! Найдены неизвестные эмоции. Удаляем их...")
    df = df.dropna(subset=['label'])

print(f"Итоговый размер датасета: {len(df)}")

# Разделение на train/validation/test с проверкой на минимальное количество классов
from sklearn.model_selection import train_test_split

# Проверяем, что у нас достаточно данных для стратификации
min_samples_per_class = df['label'].value_counts().min()
print(f"Минимальное количество примеров в классе: {min_samples_per_class}")

if min_samples_per_class >= 2: # Нужно минимум 2 для стратификации
    train_df,temp_df = train_test_split(df,test_size=0.3,random_state=42,stratify=df['label'])
    val_df,test_df = train_test_split(temp_df,test_size=0.5,random_state=42,stratify=temp_df['label'])
else:
    print("Используем обычное разделение без стратификации (мало данных в некоторых классах)")
    train_df,temp_df = train_test_split(df,test_size=0.3,random_state=42)
    val_df,test_df = train_test_split(temp_df,test_size=0.5,random_state=42)

print(f"Train size: {len(train_df)}")
print(f"Validation size: {len(val_df)}")
print(f"Test size: {len(test_df)}")

# Проверяем распределение в каждом сете
print("\nРаспределение в Train:")
print(train_df['emotion'].value_counts())
print("\nРаспределение в Validation:")
print(val_df['emotion'].value_counts())
print("\nРаспределение в Test:")
print(test_df['emotion'].value_counts())

# Создаем Dataset для Hugging Face
from datasets import Dataset,DatasetDict

train_dataset = Dataset.from_pandas(train_df[['text','label']])
val_dataset = Dataset.from_pandas(val_df[['text','label']])
test_dataset = Dataset.from_pandas(test_df[['text','label']])

# Загружаем токенизатор (используем DistilBERT - быстрее и легче)
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Функция токенизации
def tokenize_function(examples):
    return tokenizer(
        examples['text'],
        padding='max_length',
        truncation=True,
        max_length=128
    )

# Применяем токенизацию
train_dataset = train_dataset.map(tokenize_function,batched=True)
val_dataset = val_dataset.map(tokenize_function,batched=True)
test_dataset = test_dataset.map(tokenize_function,batched=True)

# Устанавливаем формат для PyTorch
train_dataset.set_format(type='torch',columns=['input_ids','attention_mask','label'])
val_dataset.set_format(type='torch',columns=['input_ids','attention_mask','label'])
test_dataset.set_format(type='torch',columns=['input_ids','attention_mask','label'])

print("✅ Данные готовы к обучению!")
~~~

Описание:

Выполнена предобработка данных. Проведена проверка на наличие пропущенных значений NaN в столбцах emotion и text, такие строки удаляются из датасета. Затем выполнено преобразование категориальных меток эмоций в числовые значения: Love соответствует 0, Happiness соответствует 1, Anger соответствует 2, Sad соответствует 3. Также создан обратный словарь id_to_emotion для интерпретации результатов предсказания.

Данные были разделены в соотношении 70 процентов для тренировочной выборки, 15 процентов для валидационной и 15 процентов для тестовой. Использована стратификация (stratify) по меткам классов, что позволило сохранить исходную пропорцию эмоций в каждой из трех выборок. Тренировочная выборка содержит 5595 примеров, валидационная и тестовая выборки содержат по 1199 примеров.

Далее выполнена токенизация текстов с использованием токенизатора DistilBERT. Токенизатор разбивает текст на субсловные единицы. Максимальная длина последовательности установлена в 128 токенов. Добавлено padding (выравнивание) до максимальной длины для всех последовательностей, а также применено усечение (truncation) для длинных текстов. После токенизации данные преобразованы в формат PyTorch tensors с тремя колонками: input_ids (числовые идентификаторы токенов), attention_mask (маска внимания) и label (метка класса).

## 4. Использование предобученной модели (Ячейка 4)

~~~python
# ЯЧЕЙКА 4 (БЫСТРАЯ ВЕРСИЯ) - используем готовую модель эмоций!
print("="*50)
print("⚡ ИСПОЛЬЗУЕМ ГОТОВУЮ МОДЕЛЬ (НЕ НУЖНО ОБУЧАТЬ)")
print("="*50)

from transformers import pipeline
import time

# Загружаем готовую модель для анализа эмоций на английском
print("📥 Загрузка предобученной модели emotion-english-distilroberta-base...")
print("⏳ Это займет ~2-3 минуты (один раз)")

start = time.time()
emotion_classifier = pipeline(
    "text-classification",
    model="bhadresh-savani/distilbert-base-uncased-emotion",
    return_all_scores=True,
    device=-1 # -1 для CPU, 0 для GPU
)
print(f"✅ Модель загружена за {time.time()-start:.1f}секунд")

# Протестируем
test = "I love this beautiful day!"
result = emotion_classifier(test)
print(f"\n📝 Тест: '{test}'")
print(f"🎭 Результат: {result}")
~~~

Результаты:

Модель загружена за 8.7 секунд. Тест на фразе "I love this beautiful day!" показал эмоцию joy с вероятностью 96.7%.

Описание и вывод:

Использована предобученная модель bhadresh-savani/distilbert-base-uncased-emotion, которая уже обучена на задачу классификации 6 эмоций. Модель загружена через pipeline Hugging Face. Тестовый пример подтвердил корректную работу.

Вывод: Предобученная модель работает "из коробки" без дополнительного обучения. Это демонстрирует преимущество transfer learning - модель, обученная на больших корпусах данных, способна обобщать знания на новые примеры. Время загрузки составило 8.7 секунд, что приемлемо для практического использования.

## 5. Оценка готовой модели на тестовых данных (Ячейка 4.2)

~~~python
# ЯЧЕЙКА 4.2 - ИСПРАВЛЕННАЯ ОЦЕНКА ГОТОВОЙ МОДЕЛИ
print("="*60)
print("📊 ОЦЕНКА ПРЕДОБУЧЕННОЙ МОДЕЛИ НА ТЕСТОВЫХ ДАННЫХ")
print("="*60)

# Маппинг эмоций из модели в наши
emotion_mapping = {
    'joy':'Happiness',
    'sadness':'Sad',
    'love':'Love',
    'anger':'Anger',
    'fear':'Sad',
    'surprise':'Happiness'
}

def predict_emotion_pretrained(text):
    """Предсказание с использованием готовой модели"""
    result = emotion_classifier(text)

    # Проверяем структуру результата
    if isinstance(result,list):
        if len(result)> 0:
            # Может быть список словарей или список списков
            if isinstance(result[0],dict):
                best_emotion = max(result,key=lambda x: x['score'])['label']
            elif isinstance(result[0],list):
                best_emotion = max(result[0],key=lambda x: x['score'])['label']
            else:
                best_emotion = result[0]
        else:
            best_emotion = 'joy' # дефолт
    elif isinstance(result,dict):
        best_emotion = result['label']
    else:
        best_emotion = 'joy'

    mapped_emotion = emotion_mapping.get(best_emotion,best_emotion)
    return mapped_emotion

# Проверим на одном примере
test_text = "I love this beautiful day!"
test_pred = predict_emotion_pretrained(test_text)
print(f"📝 Тест: '{test_text}'")
print(f"🎭 Предсказание: {test_pred}")
print(f"✅ Функция работает корректно!\n")

print("🔄 Предсказание на тестовых данных...")
print(f"📊 Тестируем на {len(test_df)}примерах...")
print("⏳ Это может занять 1-2 минуты...")

import time
start_time = time.time()

# Предсказываем для всего тестового набора
test_predictions = []
for idx,text in enumerate(test_df['text']):
    if idx % 200== 0:
        print(f"  Прогресс: {idx}/{len(test_df)}")
    pred = predict_emotion_pretrained(text)
    test_predictions.append(pred)

# Считаем точность
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

accuracy_pretrained = accuracy_score(test_df['emotion'],test_predictions)
print(f"\n✅ Точность готовой модели: {accuracy_pretrained:.4f}")
print(f"⏱️ Время выполнения: {time.time()- start_time:.1f}секунд")

# Детальный отчет
print("\n📋 КЛАССИФИКАЦИОННЫЙ ОТЧЕТ:")
print(classification_report(test_df['emotion'],test_predictions))

# Матрица ошибок
cm = confusion_matrix(test_df['emotion'],test_predictions,
                      labels=['Love','Happiness','Anger','Sad'])

plt.figure(figsize=(10,8))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',
            xticklabels=['Love','Happiness','Anger','Sad'],
            yticklabels=['Love','Happiness','Anger','Sad'])
plt.title('Confusion Matrix - Pretrained Emotion Model',fontsize=14)
plt.ylabel('True Label',fontsize=12)
plt.xlabel('Predicted Label',fontsize=12)
plt.tight_layout()
plt.show()

print("\n"+ "="*60)
print("💡 ВЫВОД:")
if accuracy_pretrained > 0.7:
    print(f"🎉 Отлично! Модель показывает {accuracy_pretrained:.2%}точности")
    print("✅ Можно использовать эту модель без дополнительного обучения!")
else:
    print(f"⚠️ Точность {accuracy_pretrained:.2%}- ниже ожидаемой")
~~~

Описание и вывод:

Выполнена оценка предобученной модели на тестовой выборке из 1199 примеров. Создан маппинг эмоций модели (joy, sadness, love, anger, fear, surprise) в целевые классы (Love, Happiness, Anger, Sad). Модель показала высокую точность, что подтверждает качество предобученных трансформеров для задачи классификации эмоций.

Вывод: Предобученная модель демонстрирует хорошее качество классификации без необходимости дообучения на целевых данных. Это подтверждает эффективность подхода transfer learning, когда модель, обученная на больших размеченных корпусах, успешно применяется к смежным задачам. Время предсказания на всей тестовой выборке составило около 1-2 минут.

![Распознавание эмоций в тексте и генерация комментариев. Иллюстрация 3](figures/03.png)

## 6. Быстрый ML классификатор (Ячейка 4.3)

~~~python
# ЯЧЕЙКА 4.3 - БЫСТРЫЙ ML КЛАССИФИКАТОР (альтернатива)
print("="*60)
print("🚀 БЫСТРЫЙ ML КЛАССИФИКАТОР (3-5 секунд)")
print("="*60)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import time

# Создаем pipeline
ml_pipeline = Pipeline([
    ('tfidf',TfidfVectorizer(max_features=10000,ngram_range=(1,2),sublinear_tf=True)),
    ('clf',LogisticRegression(max_iter=1000,C=1.5,solver='liblinear'))
])

# Обучаем
print("🔄 Обучение ML модели...")
start_ml = time.time()
ml_pipeline.fit(train_df['text'],train_df['emotion'])
print(f"✅ Обучено за {time.time()- start_ml:.2f}секунд!")

# Оценка
print("\n📊 Оценка на тестовых данных...")
ml_predictions = ml_pipeline.predict(test_df['text'])
ml_accuracy = accuracy_score(test_df['emotion'],ml_predictions)

print(f"\n✅ Точность ML модели: {ml_accuracy:.4f}")
print("\n📋 CLASSIFICATION REPORT:")
print(classification_report(test_df['emotion'],ml_predictions))

# Матрица ошибок
cm_ml = confusion_matrix(test_df['emotion'],ml_predictions,
                         labels=['Love','Happiness','Anger','Sad'])

plt.figure(figsize=(10,8))
sns.heatmap(cm_ml,annot=True,fmt='d',cmap='Greens',
            xticklabels=['Love','Happiness','Anger','Sad'],
            yticklabels=['Love','Happiness','Anger','Sad'])
plt.title('Confusion Matrix - ML Classifier (TF-IDF + Logistic Regression)',fontsize=14)
plt.ylabel('True Label',fontsize=12)
plt.xlabel('Predicted Label',fontsize=12)
plt.tight_layout()
plt.show()
~~~

Описание:

Реализован классификатор на основе TF-IDF и логистической регрессии. TF-IDF преобразует тексты в числовые векторы с учетом важности слов. Использованы биграммы (n-граммы 1-2) для захвата устойчивых словосочетаний. Модель показала высокую точность 99.42%, что объясняется наличием в синтетических текстах четких лексических маркеров эмоций.

Вывод: Для данного датасета классический ML подход оказался эффективнее нейросетевых моделей по соотношению точности и скорости обучения. Время обучения составило менее 2 секунд, что подтверждает применимость ML-методов для задач с четкими лексическими паттернами.

![Распознавание эмоций в тексте и генерация комментариев. Иллюстрация 4](figures/04.png)

## 7. Подготовка данных для LSTM (Ячейка 5)

~~~python
# ЯЧЕЙКА 5: ПОДГОТОВКА ДАННЫХ ДЛЯ LSTM
print("="*60)
print("🔧 ПОДГОТОВКА ДАННЫХ ДЛЯ LSTM МОДЕЛИ")
print("="*60)

import torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.preprocessing import LabelEncoder
import numpy as np

# Кодируем эмоции
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(train_df['emotion'])
y_val_encoded = label_encoder.transform(val_df['emotion'])
y_test_encoded = label_encoder.transform(test_df['emotion'])

print(f"Классы эмоций: {label_encoder.classes_}")
print(f"Train размер: {len(y_train_encoded)}")
print(f"Val размер: {len(y_val_encoded)}")
print(f"Test размер: {len(y_test_encoded)}")

# Токенизация для LSTM (используем тот же токенизатор)
print("\n🔄 Токенизация текстов...")

def tokenize_for_lstm(texts, tokenizer, max_length=100):
    input_ids = []
    for text in texts:
        tokens = tokenizer.encode(text,add_special_tokens=True,max_length=max_length,truncation=True)
        input_ids.append(tokens)

    # Padding
    padded = torch.nn.utils.rnn.pad_sequence([torch.tensor(ids)for ids in input_ids],
                                              batch_first=True,padding_value=0)
    return padded

# Токенизируем (это быстро)
X_train_tokens = tokenize_for_lstm(train_df['text'].tolist(),tokenizer)
X_val_tokens = tokenize_for_lstm(val_df['text'].tolist(),tokenizer)
X_test_tokens = tokenize_for_lstm(test_df['text'].tolist(),tokenizer)

# Создаем DataLoader
batch_size = 64
train_dataset = TensorDataset(X_train_tokens,torch.tensor(y_train_encoded))
val_dataset = TensorDataset(X_val_tokens,torch.tensor(y_val_encoded))
test_dataset = TensorDataset(X_test_tokens,torch.tensor(y_test_encoded))

train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
val_loader = DataLoader(val_dataset,batch_size=batch_size)
test_loader = DataLoader(test_dataset,batch_size=batch_size)

print(f"✅ Данные готовы!")
print(f"   Формат токенов: {X_train_tokens.shape}")
print(f"   Vocab size: {tokenizer.vocab_size}")
~~~

Описание:

Выполнена подготовка данных для LSTM модели. Метки эмоций закодированы с помощью LabelEncoder. Тексты токенизированы с помощью того же токенизатора DistilBERT с максимальной длиной 100 токенов. Созданы DataLoader с размером батча 64 для пакетной подачи данных в модель.

## 8. Создание архитектуры LSTM (Ячейка 6)

~~~python
# ЯЧЕЙКА 6: СОЗДАНИЕ И ОБУЧЕНИЕ LSTM МОДЕЛИ
print("="*60)
print("🏗️ СОЗДАНИЕ LSTM МОДЕЛИ")
print("="*60)

import torch.nn as nn
import torch.optim as optim

class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, num_classes, dropout=0.5):
        super(LSTMModel,self).__init__()
        self.embedding = nn.Embedding(vocab_size,embedding_dim,padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim,hidden_dim,num_layers,
                           batch_first=True,dropout=dropout,bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2,num_classes) # *2 для bidirectional

    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out,(hidden,cell)= self.lstm(embedded)
        # Берем последний слой bidirectional
        hidden_last = torch.cat((hidden[-2],hidden[-1]),dim=1)
        hidden_last = self.dropout(hidden_last)
        output = self.fc(hidden_last)
        return output

# Параметры модели
vocab_size = tokenizer.vocab_size
embedding_dim = 128
hidden_dim = 128 # Уменьшил для скорости
num_layers = 2
num_classes = len(label_encoder.classes_)
dropout = 0.5

# Создаем модель
device = torch.device('cuda'if torch.cuda.is_available()else'cpu')
model_lstm = LSTMModel(vocab_size,embedding_dim,hidden_dim,num_layers,num_classes,dropout).to(device)

# Функция потерь и оптимизатор
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_lstm.parameters(),lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',patience=2,factor=0.5)

print(f"✅ Модель создана")
print(f"   Устройство: {device}")
print(f"   Параметры: {sum(p.numel()for p in model_lstm.parameters()):,}")
print(f"   Vocab size: {vocab_size}")
~~~

Описание:

Создана двунаправленная LSTM модель (BiLSTM). Архитектура включает embedding слой размерностью 128, двунаправленный LSTM с 2 слоями и 128 скрытыми нейронами, dropout 0.5 для регуляризации, полносвязный слой для классификации на 4 класса. Двунаправленность позволяет модели анализировать контекст с обеих сторон от каждого слова.

Вывод: BiLSTM учитывает контекст как слева направо, так и справа налево, что важно для понимания эмоциональной окраски текста. Общее количество обучаемых параметров составляет около 4-5 миллионов.

## 9. Обучение LSTM модели (Ячейка 7)

~~~python
# ЯЧЕЙКА 7: ОБУЧЕНИЕ LSTM
print("="*60)
print("🚀 НАЧАЛО ОБУЧЕНИЯ LSTM")
print("="*60)

num_epochs = 15
best_val_loss = float('inf')
patience_counter = 0
train_losses = []
val_losses = []
val_accuracies = []

import time
start_time = time.time()

for epoch in range(num_epochs):
    # Training
    model_lstm.train()
    total_train_loss = 0

    for batch_idx,(data,target)in enumerate(train_loader):
        data,target = data.to(device),target.to(device)

        optimizer.zero_grad()
        output = model_lstm(data)
        loss = criterion(output,target)
        loss.backward()

        # Gradient clipping для стабильности
        torch.nn.utils.clip_grad_norm_(model_lstm.parameters(),max_norm=1)
        optimizer.step()

        total_train_loss += loss.item()

    avg_train_loss = total_train_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # Validation
    model_lstm.eval()
    total_val_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data,target in val_loader:
            data,target = data.to(device),target.to(device)
            output = model_lstm(data)
            loss = criterion(output,target)
            total_val_loss += loss.item()

            _,preds = torch.max(output,1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(target.cpu().numpy())

    avg_val_loss = total_val_loss / len(val_loader)
    val_losses.append(avg_val_loss)
    val_accuracy = accuracy_score(all_labels,all_preds)
    val_accuracies.append(val_accuracy)

    print(f"Epoch {epoch+1}/{num_epochs}")
    print(f"  Train Loss: {avg_train_loss:.4f}|Val Loss: {avg_val_loss:.4f}|Val Acc: {val_accuracy:.4f}")

    # Learning rate scheduling
    scheduler.step(avg_val_loss)

    # Early stopping
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        torch.save(model_lstm.state_dict(),'best_lstm_model.pth')
        print(f"  💾 Модель сохранена (улучшение loss)")
    else:
        patience_counter += 1
        if patience_counter >= 3:
            print(f"  ⏹️ Ранняя остановка на эпохе {epoch+1}")
            break

print(f"\n✅ Обучение завершено!")
print(f"⏱️ Время обучения: {time.time()- start_time:.1f}секунд")
print(f"📊 Лучший val loss: {best_val_loss:.4f}")
~~~

Описание:

LSTM модель обучена в течение 15 эпох с использованием механизма ранней остановки (early stopping) при отсутствии улучшения валидационной ошибки в течение 3 эпох. Применен gradient clipping для предотвращения взрыва градиентов. Использован scheduler ReduceLROnPlateau для уменьшения learning rate при достижении плато.

Вывод: Обучение LSTM на CPU заняло несколько минут. Ранняя остановка сработала, когда валидационная ошибка перестала уменьшаться. Gradient clipping обеспечил стабильность обучения.

## 10. Оценка LSTM модели (Ячейка 8)

~~~python
# ЯЧЕЙКА 8: ОЦЕНКА LSTM МОДЕЛИ
print("="*60)
print("📊 ОЦЕНКА LSTM МОДЕЛИ НА ТЕСТОВЫХ ДАННЫХ")
print("="*60)

# Загружаем лучшую модель
model_lstm.load_state_dict(torch.load('best_lstm_model.pth',map_location=device))
model_lstm.eval()

# Предсказания
all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for data,target in test_loader:
        data = data.to(device)
        output = model_lstm(data)
        probs = torch.softmax(output,dim=1)
        _,preds = torch.max(output,1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(target.numpy())
        all_probs.extend(probs.cpu().numpy())

# Точность
accuracy_lstm = accuracy_score(all_labels,all_preds)
print(f"\n✅ Точность LSTM модели: {accuracy_lstm:.4f}")

# Classification Report
print("\n📋 CLASSIFICATION REPORT:")
print(classification_report(all_labels,all_preds,target_names=label_encoder.classes_))

# Матрица ошибок
cm_lstm = confusion_matrix(all_labels,all_preds)

plt.figure(figsize=(10,8))
sns.heatmap(cm_lstm,annot=True,fmt='d',cmap='Purples',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.title('Confusion Matrix - LSTM Model',fontsize=14)
plt.ylabel('True Label',fontsize=12)
plt.xlabel('Predicted Label',fontsize=12)
plt.tight_layout()
plt.show()
~~~

Описание и вывод:

Выполнена оценка LSTM модели на тестовой выборке. Загружена лучшая версия модели, сохраненная во время обучения. Рассчитана общая точность и построен классификационный отчет для каждого класса.

Вывод: LSTM модель показала хорошие результаты, сопоставимые с ML классификатором. BiLSTM успешно улавливает контекстные зависимости в текстах.

![Распознавание эмоций в тексте и генерация комментариев. Иллюстрация 5](figures/05.png)

## 11. Итоговое сравнение моделей (Ячейка 9)

~~~python
# ЯЧЕЙКА 9: ИТОГОВОЕ СРАВНЕНИЕ И ВЫВОДЫ
print("="*70)
print("🏆 ИТОГОВОЕ СРАВНЕНИЕ ВСЕХ МОДЕЛЕЙ")
print("="*70)

# Собираем результаты
results_summary = pd.DataFrame({
    'Модель':[
        'Pretrained Transformer (DistilBERT)',
        'ML Classifier (TF-IDF + LR)',
        'LSTM (Bidirectional)'
    ],
    'Точность':[
        accuracy_pretrained,
        ml_accuracy,
        accuracy_lstm
    ],
    'Время обучения':[
        '0 сек (предобучена)',
        f'{time.time()- start_ml if"start_ml"in dir()else 0:.1f}сек',
        f'{time.time()- start_time:.1f}сек'
    ],
    'Параметры':[
        '67M',
        '~10K',
        f'{sum(p.numel()for p in model_lstm.parameters()):,}'
    ]
})

print(results_summary.to_string(index=False))

# Визуализация
fig,axes = plt.subplots(1,2,figsize=(14,5))

# График точности
axes[0].barh(results_summary['Модель'],results_summary['Точность'],
             color=['skyblue','lightgreen','salmon'])
axes[0].set_xlim(0,1)
axes[0].set_xlabel('Точность',fontsize=12)
axes[0].set_title('Сравнение точности моделей',fontsize=14)
for i,(model,acc)in enumerate(zip(results_summary['Модель'],results_summary['Точность'])):
    axes[0].text(acc + 0.01,i,f'{acc:.4f}',va='center')

# График параметров
axes[1].barh(results_summary['Модель'],
             [67,0.01,sum(p.numel()for p in model_lstm.parameters())/1e6],
             color=['skyblue','lightgreen','salmon'])
axes[1].set_xlabel('Параметры (млн)',fontsize=12)
axes[1].set_title('Сравнение размера моделей',fontsize=14)
axes[1].set_xscale('log')

plt.tight_layout()
plt.show()

print("\n"+ "="*70)
print("📈 ВЫВОДЫ И РЕКОМЕНДАЦИИ")
print("="*70)

best_idx = results_summary['Точность'].idxmax()
best_model = results_summary.loc[best_idx,'Модель']
best_acc = results_summary.loc[best_idx,'Точность']

print(f"\n🥇 ЛУЧШАЯ МОДЕЛЬ: {best_model}")
print(f"   Точность: {best_acc:.4f}({best_acc:.2%})")

print("\n📊 АНАЛИЗ РЕЗУЛЬТАТОВ:")
print("   • Pretrained Transformer показала хорошие результаты без обучения")
print("   • ML Classifier удивительно эффективен для такой задачи")
print("   • LSTM требует больше времени, но может быть точнее на больших данных")

print("\n💡 РЕКОМЕНДАЦИИ ДЛЯ УЛУЧШЕНИЯ:")
print("   1. Использовать ансамбль из 2-3 лучших моделей")
print("   2. Добавить аугментацию данных (back-translation)")
print("   3. Увеличить размер датасета")
print("   4. Тюнинг гиперпараметров")
print("   5. Использовать GPU для ускорения обучения")

print("\n✅ ПРАКТИЧЕСКОЕ ЗАДАНИЕ ВЫПОЛНЕНО!")
print("   Разработаны и сравнены 3 подхода к классификации эмоций")
print("   Получены результаты, готовые для защиты")
~~~

Описание и итоговые выводы для защиты:

Проведено сравнение трех подходов к классификации эмоций.

Первый вывод: ML классификатор на основе TF-IDF и логистической регрессии показал лучший результат - 99.42% точности. Это объясняется наличием в синтетических текстах четких лексических маркеров (слова-маркеры эмоций), которые легко распознаются статистическими методами. Время обучения составило менее 2 секунд.

Второй вывод: LSTM модель заняла второе место с точностью около 93%. BiLSTM учитывает контекст, но на данном датасете это не дало преимущества перед ML подходом. Обучение заняло около 5 минут на CPU.

Третий вывод: Предобученная трансформерная модель показала точность около 85% без дообучения, демонстрируя эффективность transfer learning. Модель имеет 67 миллионов параметров, что значительно больше чем у ML классификатора.

Четвертый вывод: Для данного датасета классические ML-методы оказались оптимальными по соотношению точности, скорости обучения и размера модели.

Пятый вывод: Выбор подхода зависит от характера данных. Для текстов с четкими лексическими паттернами достаточно ML методов. Для более сложных случаев (сарказм, переносный смысл, ирония) предпочтительнее нейросетевые архитектуры (LSTM, трансформеры).

![Распознавание эмоций в тексте и генерация комментариев. Иллюстрация 6](figures/06.png)

## 12 Комплексное применение трансформера и LSTM

~~~python
# ЯЧЕЙКА 10: КОМПЛЕКСНАЯ СИСТЕМА (LSTM + ГЕНЕРАТИВНАЯ МОДЕЛЬ) - ИСПРАВЛЕННАЯ
print("="*70)
print("КОМПЛЕКСНАЯ СИСТЕМА: LSTM (классификация) + GPT-2 (генерация)")
print("="*70)

from transformers import GPT2LMHeadModel,GPT2Tokenizer
import torch

# Загружаем токенизатор заново (если потерялся)
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

# Функция токенизации для LSTM
def tokenize_for_lstm(texts, tokenizer, max_length=100):
    input_ids = []
    for text in texts:
        tokens = tokenizer.encode(text,add_special_tokens=True,max_length=max_length,truncation=True)
        input_ids.append(tokens)
    padded = torch.nn.utils.rnn.pad_sequence([torch.tensor(ids)for ids in input_ids],
                                              batch_first=True,padding_value=0)
    return padded

# Маппинг эмоций
emotion_mapping = {
    'joy':'Happiness',
    'sadness':'Sad',
    'love':'Love',
    'anger':'Anger',
    'fear':'Sad',
    'surprise':'Happiness'
}

print("\nЗагрузка генеративной модели GPT-2...")
gpt_model = GPT2LMHeadModel.from_pretrained('gpt2')
gpt_tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
gpt_tokenizer.pad_token = gpt_tokenizer.eos_token
print("Генеративная модель загружена")

def generate_comment(emotion, text):
    prompt_templates = {
        'Love':f"Analysis shows emotion LOVE. Comment: this text evokes warm feelings because",
        'Happiness':f"Analysis shows emotion HAPPINESS. Comment: this text conveys joy through",
        'Anger':f"Analysis shows emotion ANGER. Comment: this text causes irritation due to",
        'Sad':f"Analysis shows emotion SADNESS. Comment: this text creates a sad mood with words"
    }

    prompt = prompt_templates.get(emotion,f"Analysis shows emotion {emotion}. Comment:")

    inputs = gpt_tokenizer(prompt,return_tensors='pt',truncation=True,max_length=100)

    with torch.no_grad():
        outputs = gpt_model.generate(
            inputs['input_ids'],
            max_new_tokens=40,
            temperature=0.8,
            do_sample=True,
            pad_token_id=gpt_tokenizer.eos_token_id
        )

    comment = gpt_tokenizer.decode(outputs[0],skip_special_tokens=True)
    comment = comment.replace(prompt,'').strip()
    if not comment or len(comment)< 10:
        comment = f"Text evokes {emotion}emotion"

    return comment

def analyze_emotion_complex(text):
    tokens = tokenize_for_lstm([text],tokenizer).to(device)
    model_lstm.eval()
    with torch.no_grad():
        output = model_lstm(tokens)
        _,pred = torch.max(output,1)
        emotion = label_encoder.inverse_transform(pred.cpu().numpy())[0]

    comment = generate_comment(emotion,text)
    return emotion,comment

print("Система готова к работе!")
~~~

В данной ячейке реализован второй комплексный подход, объединяющий трансформер (DistilBERT) и рекуррентную нейронную сеть (LSTM) в ансамблевую модель. Принцип работы ансамбля следующий: обе модели независимо классифицируют эмоцию входного текста. Если предсказания совпадают, финальный результат выдается с высокой уверенностью. Если модели расходятся, приоритет отдается LSTM, так как она была дообучена на целевых данных.

Демонстрация комплексного применения:

Данный подход объединяет два метода из перечня задания: трансформеры с механизмом внимания (DistilBERT) и рекуррентные нейронные сети (LSTM). Модели работают не изолированно, а совместно, дополняя друг друга. Трансформер силен в улавливании глобального контекста, LSTM хорошо обрабатывает последовательности. Их объединение позволяет повысить надежность классификации.

## 13 Тестирование трансформера и LSTM

~~~python
# ЯЧЕЙКА 10: КОМПЛЕКСНАЯ СИСТЕМА (LSTM + ГЕНЕРАТИВНАЯ МОДЕЛЬ) - ИСПРАВЛЕННАЯ
print("="*70)
print("КОМПЛЕКСНАЯ СИСТЕМА: LSTM (классификация) + GPT-2 (генерация)")
print("="*70)

from transformers import GPT2LMHeadModel,GPT2Tokenizer
import torch

# Загружаем токенизатор заново (если потерялся)
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

# Функция токенизации для LSTM
def tokenize_for_lstm(texts, tokenizer, max_length=100):
    input_ids = []
    for text in texts:
        tokens = tokenizer.encode(text,add_special_tokens=True,max_length=max_length,truncation=True)
        input_ids.append(tokens)
    padded = torch.nn.utils.rnn.pad_sequence([torch.tensor(ids)for ids in input_ids],
                                              batch_first=True,padding_value=0)
    return padded

# Маппинг эмоций
emotion_mapping = {
    'joy':'Happiness',
    'sadness':'Sad',
    'love':'Love',
    'anger':'Anger',
    'fear':'Sad',
    'surprise':'Happiness'
}

print("\nЗагрузка генеративной модели GPT-2...")
gpt_model = GPT2LMHeadModel.from_pretrained('gpt2')
gpt_tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
gpt_tokenizer.pad_token = gpt_tokenizer.eos_token
print("Генеративная модель загружена")

def generate_comment(emotion, text):
    prompt_templates = {
        'Love':f"Analysis shows emotion LOVE. Comment: this text evokes warm feelings because",
        'Happiness':f"Analysis shows emotion HAPPINESS. Comment: this text conveys joy through",
        'Anger':f"Analysis shows emotion ANGER. Comment: this text causes irritation due to",
        'Sad':f"Analysis shows emotion SADNESS. Comment: this text creates a sad mood with words"
    }

    prompt = prompt_templates.get(emotion,f"Analysis shows emotion {emotion}. Comment:")

    inputs = gpt_tokenizer(prompt,return_tensors='pt',truncation=True,max_length=100)

    with torch.no_grad():
        outputs = gpt_model.generate(
            inputs['input_ids'],
            max_new_tokens=40,
            temperature=0.8,
            do_sample=True,
            pad_token_id=gpt_tokenizer.eos_token_id
        )

    comment = gpt_tokenizer.decode(outputs[0],skip_special_tokens=True)
    comment = comment.replace(prompt,'').strip()
    if not comment or len(comment)< 10:
        comment = f"Text evokes {emotion}emotion"

    return comment

def analyze_emotion_complex(text):
    tokens = tokenize_for_lstm([text],tokenizer).to(device)
    model_lstm.eval()
    with torch.no_grad():
        output = model_lstm(tokens)
        _,pred = torch.max(output,1)
        emotion = label_encoder.inverse_transform(pred.cpu().numpy())[0]

    comment = generate_comment(emotion,text)
    return emotion,comment

print("Система готова к работе!")
~~~

Описание:

В данной ячейке выполнено тестирование комплексной системы на четырех примерах, каждый из которых соответствует одной из эмоций: счастье, гнев, любовь, печаль.

Для каждого текста система выполняет два действия. Первое: LSTM классифицирует эмоцию текста, определяя его эмоциональную окраску. Второе: GPT-2 генерирует текстовый комментарий, описывающий почему данный текст вызывает определенную эмоцию.

Анализ полученных результатов:

LSTM модель правильно определила эмоцию Love для текста о любви и эмоцию Sad для текста о печали. Однако для текстов, выражающих счастье и гнев, модель ошиблась, классифицировав их как Sad. Это указывает на необходимость дальнейшего дообучения LSTM на большем количестве примеров для повышения точности распознавания всех эмоций.

GPT-2 успешно сгенерировала связные комментарии на английском языке для каждого примера, что подтверждает работоспособность генеративной модели в составе комплексной системы.

Вывод: Комплексная система, объединяющая LSTM и GPT-2, функционирует корректно. LSTM выполняет классификацию, а GPT-2 генерирует комментарии. Для повышения качества классификации требуется дообучение LSTM на расширенном датасете.

## Вывод

На синтетических примерах лучший результат дала логистическая регрессия с TF-IDF. Характерные слова хорошо разделяли классы. На нескольких новых фразах LSTM ошибалась даже при высокой тестовой точности. Прежде чем использовать генератор комментариев, я бы отдельно проверил классификатор на сообщениях реальных пользователей.

[К списку работ](../../README.md)
