# Ноутбуки и данные

Здесь я собрал 12 учебных ноутбуков из заданий РТУ МИРЭА. В них я убрал сохранённые выводы и служебные данные среды. В примере YOLO я добавил остановку при конфликте имён файлов. Мои решения и результаты собраны в [отчётах](../README.md).

| Пример | Откуда берутся данные |
|---|---|
| [Регрессия](regression.ipynb) | Три варианта часового трафика я вынес из ячеек в [CSV](traffic). Первая строка содержит часы, вторая — Мбит/с |
| [kNN](knn.ipynb), [дерево](tree.ipynb), [ансамбли](ensembles.ipynb) | Синтетические точки Moons и Circles генерируются в коде |
| [Предобработка](preprocessing.ipynb) | `fetch_kddcup99` запрашивает 10% KDD Cup 99. В [моём эксперименте](../ml/03-preprocessing) я использовал отдельную синтетическую выборку |
| [MLP](mlp.ipynb) | Встроенный в scikit-learn набор Digits |
| [CIFAR-10](cifar.ipynb) и [MNIST](mnist.ipynb) | Датасеты torchvision. При первом запуске нужна сеть |
| [Перенос обучения](transfer.ipynb) | Для Colab нужна папка `dataset_transport_mini` с каталогами `train`, `valid` и `test`. Исходного архива здесь нет. Для отдельного эксперимента с MobileNetV3 я использовал [Vehicle Type Recognition](https://github.com/michelpf/dataset-vehicle-type-recognition) |
| [Haar и SIFT](cascades.ipynb) | Olivetti Faces и LFW через scikit-learn. Для LBPH нужна сборка OpenCV с модулем `face` |
| [YOLO](yolo.ipynb) и [Faster R-CNN](faster-rcnn.ipynb) | Ноутбуки используют FiftyOne для загрузки изображений COCO. Мой [эксперимент на CPU](../vision/08-detection) использует COCO128 и val2017 |

Для ноутбуков я рекомендую отдельное окружение Jupyter и пустой рабочий каталог. В примерах есть установка библиотек, скачивание весов и запись файлов. Набор зависимостей различается. Чтобы быстро проверить обучение без внешних датасетов, можно запустить [классические модели](../ml/compare.py) или [сжатие CNN](../compression).
