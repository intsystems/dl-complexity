# Установка и сборка документации

## Установка из PyPI

Нужны Python 3.11+ и PyTorch 2.2+. Рекомендуем устанавливать пакет в виртуальное окружение.

```bash
python -m pip install dl-complexity
```

Имя для импорта в Python — `dl_complexity`.

## Установка из репозитория

Склонируйте репозиторий, чтобы запустить ноутбуки, тесты или собрать документацию:

```bash
git clone https://github.com/intsystems/dl-complexity.git
cd dl-complexity
```

GPU, внешние датасеты и доступ к сети
после установки зависимостей для демонстрации prequential coding не нужны.
Из корня репозитория:

```bash
python -m venv .venv
```

Активация в PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Активация в Linux/macOS:

```bash
source .venv/bin/activate
```

Установка библиотеки для разработки:

```bash
python -m pip install -e ".[test,docs]"
```

Для локальной установки из исходников без инструментов разработки достаточно `python -m pip install .`.

Для [всех пяти ноутбуков](demo.md) установите дополнительные зависимости,
включая JupyterLab, torchvision, pandas и scikit-learn:

```bash
python -m pip install -e ".[demo]"
python -m jupyterlab examples/
```

Для первого запуска 01–03 понадобится скачать Fashion-MNIST или MNIST.
Обзорный ноутбук и 04 на Digits после установки работают без сети.

## Проверка

```bash
python examples/quickstart.py
python examples/prequential_demo.py
python -m pytest -q
```

Чтобы проверить только последовательное кодирование и пример с MLP, выполните:

```bash
python -m pytest tests/test_coding.py tests/test_prequential_demo.py -q
python -m pytest tests/test_analytical_codes_bounds.py -q -k "online or blockwise or replay or temperature"
```

## HTML-документация

Используются Sphinx, тема Read the Docs и MyST для Markdown. Публичные
сигнатуры и описания API берутся непосредственно из Python-модулей.
Из корня проекта:

```bash
python -m sphinx -b html -W --keep-going docs docs/_build/html
python -m sphinx -b doctest -W docs docs/_build/doctest
```

Откройте `docs/_build/html/index.html` обычным браузером. Сайт содержит
навигацию, поиск, формулы и ссылки на исходники. Для отображения формул
браузер загружает MathJax; сама сборка не скачивает датасеты и не обучает сеть.
`-W` делает предупреждения сборки ошибками. Промежуточные файлы игнорируются Git.

Workflow `.github/workflows/docs.yml` проверяет сборку, исполняемые примеры
документации, запуск обзорного `examples/demo.ipynb` и тесты последовательного кодирования,
затем сохраняет HTML как артефакт CI.

## Публикация сайта через GitHub Pages

После каждого push в `master`, в том числе после слияния pull request,
GitHub Actions автоматически публикует [документацию](https://intsystems.github.io/dl-complexity/).
В pull request сайт только собирается и проверяется. Если проверки завершатся
с ошибкой, опубликованная версия не изменится. HTML из `docs/_build/` добавлять в Git не нужно.

Для первоначальной настройки в **Settings → Pages → Build and deployment → Source**
выберите **GitHub Actions**. Если окружение `github-pages` требует одобрения,
публикация дождётся подтверждения назначенного reviewer.

Статус сборки и публикации можно проверить в **Actions → Documentation and prequential checks**:
сначала выполняется задание `docs`, затем `deploy`. Чтобы повторно опубликовать сайт
без нового коммита, нажмите **Run workflow** и выберите ветку `master`.
Для ручного запуска нужны права записи в репозиторий.

Без публикации сайт можно скачать как ZIP-артефакт
`dl-complexity-documentation` из успешного workflow, распаковать и открыть
`index.html`. Для скачивания артефактов GitHub требуется вход в аккаунт.

Настройка соответствует официальной документации GitHub:
[источник публикации](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site),
[workflow Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages),
[ручной запуск](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow).
