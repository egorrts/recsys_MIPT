# Данные Дзена
Цатурян Егор

[Скачать архив по ссылке из задания](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0)

1. Распаковать внешний tar.gz. Поместить user_ratings.gz и item_meta.gz непосредственно в hw2/data/ без повторной распаковки. Внутри находятся CSV с заголовками. Файл item_counts.csv для запуска не нужен.
2. Из hw2 в чистом окружении Python 3.12 выполнить `python -m pip install -r requirements.txt` и `python -m jupyter lab experiments.ipynb`. Выбрать ядро этого окружения и выполнить Run All. Рекомендуется 8 ГБ свободной оперативной памяти. GPU не нужен.
3. При другом расположении задать DZEN_DATA до запуска Jupyter. Для повторения выборки сохранить порядок строк исходного архива.

В user_ratings.gz нужны userId, trainRatings, testRatings. В item_meta.gz нужны itemId, title, content. Идентификаторы читаются как целые числа. В ноутбуке personal_ids содержит десять ID в строке для каждого пользователя в порядке sample, userId хранится в sample[u][0]. Сырые данные и выдачи на диск не экспортируются.
