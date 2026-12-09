# Сложность моделей

Два классификатора видят одни и те же 100 наблюдений. Первый оценивает
общую вероятность положительного ответа. Второй знает, к какой из двух
групп относится объект, и оценивает две вероятности. На обучающей выборке
второй не проиграет: он всегда может приравнять одну вероятность к другой.
**Какого выигрыша достаточно, чтобы оправдать второй параметр?**

```{raw} html
:file: comparison.html
```

В каждой группе по 50 наблюдений. Передвиньте ползунок на одно деление
вправо: общее число положительных ответов не изменится, а решение BIC
изменится. [Разберём расчёт на бумаге и в Python](first_comparison.md).

## Как работать с пособием

**Если вы выбираете оценку для своей модели**, начните с [выбора метода](methods.md).
По сохранённым весам можно узнать норму матрицы, но нельзя восстановить,
с какой вероятностью сеть предсказывала метки в начале обучения.
В [руководстве по библиотеке](library_guide.md) разобрано, какие входы понадобятся
для каждого расчёта и что останется проверить самостоятельно.

**Если вы хотите поставить эксперимент**, проследите за одной сетью
[по мере обучения](prequential.md). Затем [запустите пример на CPU](demo.md)
и посмотрите, [почему оценки на новых данных могут разойтись](experiments.md).
Условия сравнения здесь столь же важны, как сама формула.

```{toctree}
:hidden:
:maxdepth: 2
:caption: Первое знакомство

first_comparison
installation
library_guide
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Методы и эксперименты

methods
prequential
demo
experiments
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Справочник

architecture
extending
api/index
```

## Исходники и материалы

DL Complexity — библиотека для PyTorch. [Установка](installation.md) нужна для
запуска примеров. Формулы и ход вычислений можно читать без неё.

- [Устройство библиотеки](architecture.md) и [справочник Python API](api/index.rst).
- [Код проекта](https://github.com/intsystems/dl-complexity) и [разбор вычислений](https://github.com/intsystems/dl-complexity/blob/master/docs/CODE_WALKTHROUGH.md).
- [Проверки на аналитических примерах](https://github.com/intsystems/dl-complexity/blob/master/tests/README.md), [литература](https://github.com/intsystems/dl-complexity/blob/master/literature/README.md) и [презентация проекта](https://github.com/intsystems/dl-complexity/blob/master/presentation/README.md).
