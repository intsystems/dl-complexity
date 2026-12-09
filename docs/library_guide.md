# Как сравнивать модели с DL Complexity

Пусть мы измерили одну величину четыре раза и получили 1, 2, 4 и 5.
Можно описать эти наблюдения одним средним. А если первые два измерения
сделаны в одном режиме, а последние два в другом? У каждого режима будет
своё среднее, и ошибка на этих данных уменьшится. Стоит ли ради этого
вводить ещё один параметр?

В разделе 4 мы посчитаем обе части BIC вручную и сверим их с результатом
PyTorch. Затем изменим вопрос: как оценить прогноз, если веса неизвестны
точно? Сколько бит потребовалось бы на передачу меток, если модель учится
по ходу сообщения? Наконец, что можно сказать об ошибке модели, которую
мы уже сжали?

Для работы понадобятся [установленная библиотека](installation.md) и знание
основ PyTorch. Полные сигнатуры собраны в [справочнике API](api/index.rst),
более крупные примеры — в [демонстрационном ноутбуке](../examples/demo.ipynb).

## 1. Что делает библиотека

Для BIC нужны три числа: логарифм правдоподобия при найденных параметрах,
число свободных параметров и размер выборки. Если они уже есть, достаточно
передать их оценщику. Если есть только обученная модель и данные, библиотека
может вычислить эти числа. У обоих способов один и тот же результат при
совпадающих входах.

```text
Модель + likelihood + данные         Готовые численные входы
             |                               |
             +---------- check --------------+
                           |
                        estimate
                           |
                   ComplexityResult
```

Сеть, которая возвращает среднее 3, ещё не говорит, насколько правдоподобно
измерение 5. При стандартном отклонении 1 это отклонение на две сигмы,
при 0,1 — уже на двадцать. Поэтому слева на схеме нужна модель наблюдений
(`likelihood`). Она связывает прогноз сети с вероятностью или плотностью
наблюдаемого ответа. Отрицательный логарифм правдоподобия обозначают NLL.

Функция потерь при обучении может включать регуляризацию или усреднять
ошибки по батчу. Использовать её значение вместо суммарной NLL без проверки
нельзя. Метод `estimate` может вызвать модель и вычислить правдоподобие,
но обучение, получение выборки из апостериорного распределения и сжатие
нужно запускать отдельно.

## 2. Основные объекты

Удобно разделить то, что меняется независимо. В `ModelContext` поместим
модель и закон шума, а в `DataSource` — сами измерения. Тогда можно сменить
модель, оставив данные прежними. Если данные поступают из генератора, для
повторного прохода нужен новый итератор или заранее сохранённые батчи.

Импорт: `from dl_complexity import ...`.

| Объект | Назначение | Основные параметры |
| --- | --- | --- |
| `ModelContext` | Модель и её вероятностное описание | `model`; необязательные `likelihood`, `loss`, `training` |
| `DataSource` | Источник батчей | `batches`, `n_observations=None`, `data_id=None` |
| `DataSource.from_tensors(x, y)` | Обернуть готовые тензоры одним батчем | `inputs`, `targets`, `data_id=None` |
| `TrainingRecipe` | Описание явного обучения | `train`, `objective`, `config={}` |
| `Provenance` | Идентификаторы входов | `state_id=None`, `data_id=None`, `likelihood_id=None` |
| `ComplexitySuite` | Вызвать несколько оценщиков | `methods`, `errors="raise"` |

Дополнительные поля `ModelContext`: `state_id`, `likelihood_id`,
`loss_likelihood_relation="unspecified"`, `runs`. Идентификаторы помогают обнаружить
противоречия между входами, но не являются контрольными суммами.

`context.structure` показывает модули и параметры без запуска модели.
`ModelContext.from_checkpoint(path, model_factory=..., map_location="cpu", **kwargs)`
загружает `state_dict` в заданную архитектуру; архитектуру нужно передать самому.

## 3. Общие методы check и estimate

Верхняя пара вызовов соответствует левой стороне схемы, нижняя — правой.
Здесь `method` обозначает выбранный оценщик, а `prepared` — подготовленные
для него данные. Полный пример с импортами приведён в следующем разделе.

```python
report = method.check(context, data=data)
result = method.estimate(context, data=data)

# Альтернатива: передать готовый вход вместо вычислений по модели.
report = method.check(inputs=prepared)
result = method.estimate(inputs=prepared)
```

| Параметр | Что передавать |
| --- | --- |
| `context=None` | `ModelContext`, если метод поддерживает прямую оценку модели |
| `data=None` | `DataSource` для вычислений по данным |
| `inputs=None` | Подготовленную запись нужного типа; она заменяет расчёт входов по модели |

`check` возвращает `RequirementReport`: поля `status`, `missing`, `actions`,
`assumptions` и свойство `ready`. Статусы: `READY`, `MISSING_INPUTS`,
`PREPARATION_REQUIRED`, `UNSUPPORTED`. Готовность входов не доказывает, что модель
достигла MLE/MAP, posterior сошёлся или выполнены статистические предпосылки.

`estimate` возвращает `ComplexityResult`:

| Поле | Значение |
| --- | --- |
| `method` | Название метода |
| `kind` | Что именно оценено |
| `primary` | Основная величина; у диагностик может быть `None` |
| `quantities` | Именованные составляющие результата |
| `assumptions` | Условия и ограничения |
| `config` | Настройки расчёта |
| `provenance` | Идентификаторы входов |
| `elapsed_seconds` | Время оценки; отдельно выполненная подготовка сюда не входит |

Каждая `Quantity` хранит `value`, `unit`, `normalization`. Вызов
`quantity.to("bits")` переводит nats в bits, а `quantity.per_observation(n)`
делит допустимую суммарную величину на число объектов.
`native_ic`, кодовую длину и вероятность риска нельзя произвольно переводить друг в друга.

## 4. Пример: модель → BIC → результат

Пусть ошибки измерений независимы и распределены нормально с известным
стандартным отклонением $\sigma=1$. Сначала подберём одно среднее $\mu$.
Поскольку вход каждого наблюдения равен единице, линейный слой без смещения
возвращает одно и то же значение $\mu$ для всех четырёх строк.

При единичной дисперсии удвоенная NLL равна

$$
-2\log p(y\mid\mu)=n\log(2\pi)+\sum_{i=1}^{n}(y_i-\mu)^2.
$$

Первое слагаемое не зависит от $\mu$. Сумма квадратов минимальна на
выборочном среднем, поэтому оценка максимального правдоподобия (MLE)
равна $(1+2+4+5)/4=3$. Именно это число мы запишем в вес слоя.
Из корня проекта библиотеку можно установить командой `python -m pip install -e .`.

```python
import torch
from torch import nn

from dl_complexity import DataSource, ModelContext
from dl_complexity.criteria import BIC
from dl_complexity.integrations.torch import GaussianLikelihood

x = torch.ones(4, 1, dtype=torch.float64)
y = torch.tensor([[1.], [2.], [4.], [5.]], dtype=torch.float64)
model = nn.Linear(1, 1, bias=False, dtype=torch.float64)
with torch.no_grad():
    model.weight.fill_(3.)

context = ModelContext(model, likelihood=GaussianLikelihood(sigma=1.))
data = DataSource.from_tensors(x, y)
method = BIC()
assert method.check(context, data=data).ready
result = method.estimate(context, data=data)
print(result.primary.value.item())  # 18.737802626757272
print(result.primary.unit)          # native_ic
```

**Откуда взялось 18,74?** Остатки равны $-2,-1,1,2$, сумма их квадратов — 10.
В BIC к удвоенной NLL добавляется штраф $k\log n$ за $k$ свободных параметров.
Поскольку дисперсия известна, мы подбирали только один параметр.

| Слагаемое | Расчёт | Где найти в результате |
| --- | ---: | --- |
| Удвоенная NLL | $4\log(2\pi)+10\approx17{,}352$ | `result.quantities["deviance"]` |
| Штраф | $\log 4\approx1{,}386$ | `result.quantities["penalty"]` |
| BIC | $17{,}352+1{,}386\approx18{,}738$ | `result.primary` |

**А если средних два?** Предположим, режим каждого измерения известен заранее.
В первом режиме среднее равно 1,5, во втором — 4,5. Теперь каждое наблюдение
отклоняется от своего прогноза на 0,5 по модулю. Сумма квадратов стала равна
$4\cdot0{,}5^2=1$. Удвоенная NLL уменьшилась на 9, а штраф вырос на $\log 4$.

Во втором способе вызова достаточно передать эти числа. Сохраним `context`
и `data` первой модели: они ещё понадобятся.

```python
import math
from dl_complexity.criteria import FitStatistics

two_means = FitStatistics(
    log_likelihood=-0.5 * (4 * math.log(2 * math.pi) + 1),
    k=2,
    n=4,
)
other = method.estimate(inputs=two_means)
print(round(other.primary.value.item(), 3))  # 11.124
```

По BIC предпочтительнее модель с двумя средними: значение критерия меньше
на $9-\log 4\approx7{,}61$. Если бы мы перебирали границы групп после просмотра
ответов, этот расчёт не учитывал бы сам поиск разбиения. А при четырёх
наблюдениях даже для заранее заданных групп это упражнение на арифметику
критерия: его асимптотическое обоснование не гарантирует качество прогноза
на следующем измерении.

В `GaussianLikelihood(sigma=1.0)` параметр `sigma` — известное положительное
стандартное отклонение шума. Для классификации используют
`CategoricalLikelihood()` без параметров: модель возвращает logits, метки — индексы классов.

## 5. Информационные критерии

Почему два критерия могут выбрать разные модели? Обозначим через $G$
уменьшение удвоенной NLL при добавлении одного параметра. Для AIC улучшение
должно превысить 2, для BIC — $\log n$, для HQIC — $2\log\log n$.
При $n=4$ выигрыш в 1,5 прошёл бы порог BIC, но не AIC. При $n=100$
именно BIC требует большего выигрыша, чем AIC. Сравнивать следует модели
по одному критерию на одних данных, а не величину AIC одной модели с BIC другой.

Импорт: `from dl_complexity.criteria import ...`.

| Метод / вход | Что делает | Параметры |
| --- | --- | --- |
| `AIC`, `BIC`, `HQIC` | Сочетают log likelihood и штраф за размер модели | `parameter_count="trainable"` |
| `WAIC()` | Критерий по pointwise likelihood при posterior-выборках | Настраиваемых параметров нет |
| `FitStatistics` | Вход AIC/BIC/HQIC | `log_likelihood`, `k`, `n=None`, `provenance=None` |
| `PosteriorLogLikelihood` | Вход WAIC | `log_likelihood` формы `[S, N]`, `provenance=None` |

`parameter_count`: `"trainable"` — обучаемые параметры, `"all"` — все параметры,
целое число — явно заданная статистическая размерность. При передаче `FitStatistics`
используется его `k`. `log_likelihood` — сумма натуральных логарифмов по данным,
не средняя loss. Для BIC/HQIC требуется `n > 1`.

**Почему WAIC нужна матрица?** В строке $s$ стоят логарифмы правдоподобия
для одного набора весов из апостериорного распределения. Столбец $i$
отвечает одному и тому же наблюдению при разных весах. Для каждого столбца
WAIC2 сначала усредняет вероятности или плотности, затем берёт логарифм
и вычитает поправку за разброс логарифмов. Если $\ell_{si}$ — элемент матрицы,

$$
\mathrm{WAIC}=-2\sum_{i=1}^N\left[
\log\left(\frac{1}{S}\sum_{s=1}^S e^{\ell_{si}}\right)
-\operatorname{Var}_s(\ell_{si})\right].
$$

Для выборочной дисперсии с делителем $S-1$ нужны хотя бы две реализации весов.
Повторение одного и того же набора весов даст нулевую поправку, даже если
неопределённость велика. Вернуть её из одной суммы по всей выборке тоже нельзя.
Основные значения критериев возвращаются в `native_ic`.

### Общая подготовка и несколько методов

`prepare_fit_statistics(context, data=..., parameter_count="trainable")`
вычисляет likelihood один раз. Пример продолжает предыдущий код:

```python
from dl_complexity import ComplexitySuite
from dl_complexity.criteria import AIC, HQIC
from dl_complexity.integrations.torch import prepare_fit_statistics

stats = prepare_fit_statistics(context, data=data)
suite = ComplexitySuite({"aic": AIC(), "bic": BIC(), "hqic": HQIC()})
outcomes = suite.estimate(inputs={name: stats for name in suite.methods})
for name, outcome in outcomes.items():
    print(name, outcome.result.primary.value.item())
```

У `ComplexitySuite` параметр `errors="raise"` означает остановку при ошибке,
`errors="collect"` — сохранение отдельных исходов с полями `result`,
`requirements`, `error`. `inputs` здесь — словарь по именам методов.
Suite не создаёт общий cache автоматически и не выбирает «лучший» метод.

## 6. Байесовские оценки

В примере с BIC мы подставили в правдоподобие одно значение среднего.
В байесовской постановке можно спросить, какую вероятность или плотность
модель приписывала данным $D$ до того, как увидела их. Для этого усредняют
правдоподобие по априорному распределению весов $p(\theta)$:

$$
p(D)=\int p(D\mid\theta)\,p(\theta)\,d\theta.
$$

Эту величину называют маргинальным правдоподобием, или evidence. Две модели
с одинаковой максимальной плотностью могут иметь разное evidence: важна
также априорная масса области хороших параметров. Ниже три способа работать
с величиной $-\log p(D)$, когда сам интеграл вычислить трудно.

Импорт: `from dl_complexity.bayesian import ...`.

| Метод | Вход | Результат |
| --- | --- | --- |
| `WBIC()` | `TemperedLikelihood` | Средняя суммарная NLL при `beta=1/log(n)` |
| `VariationalCode()` | `VariationalTerms` | `expected_nll + kl_divergence`, отрицательный ELBO |
| `KFACLaplace()` | `LaplaceTerms` или `KFACFactors` | Приближение отрицательного log evidence |

При вариационном подходе мы выбираем распределение весов $q$ и считаем

$$
F(q)=\mathbb E_q[-\log p(D\mid\theta)]
+\mathrm{KL}(q\,\|\,p(\theta)).
$$

По формуле Байеса $F(q)=-\log p(D)+\mathrm{KL}(q\,\|\,p(\theta\mid D))$.
Значит, при точном вычислении ожиданий превышение над целевой величиной
равно расхождению с апостериорным распределением. Оценка по конечной
случайной выборке может отклониться в обе стороны. Если меняется семейство
$q$, вместе с моделью мы сравниваем и качество приближения.

У всех трёх методов настройки задаются при подготовке входов. Результаты —
в натах, но это не делает три приближения взаимозаменяемыми.

| Подготовленный вход | Поля |
| --- | --- |
| `TemperedLikelihood` | `log_likelihood`: вектор `[S]` суммарных log likelihood; `n`; `beta`; `provenance=None` |
| `VariationalTerms` | `expected_nll`, `kl_divergence`, `n=None`, `kl_estimator="analytic"`, `provenance=None` |
| `LaplaceTerms` | `log_likelihood`, `log_prior`, `dimension`, `logdet_precision`, `provenance=None` |
| `KFACFactors` | `log_likelihood`, `log_prior`, `blocks`, `prior_precision`, `curvature_kind`, `provenance=None` |
| `KroneckerBlock` | `activation_factor`, `output_factor`, `scale=1.0` |

`kl_estimator` принимает `"analytic"`, `"monte_carlo"`, `"supplied"`.
Likelihood и NLL суммируются по всей выборке; KL не масштабируется по числу батчей.
Для evidence через Laplace нужна точка MAP и согласованная полная precision.

Функции подготовки:

```text
prepare_variational_terms(q, prior, total_nll, *,
    n_samples=1, n=None, analytic_kl=True, provenance=None)

prepare_gaussian_linear_kfac(model, x, y, *,
    noise_std, prior_precision, provenance=None)
```

`q` и `prior` — распределения PyTorch, `total_nll(theta)` — суммарная NLL для
параметров `theta`, `n_samples` — число выборок для ожидания.
`noise_std` — стандартное отклонение Gaussian-шума, `prior_precision` — точность
изотропного Gaussian prior. Для Gaussian `nn.Linear` доступна точная кривизна.
Для классификации `prepare_mlp_kfac(model, x, y, prior_precision=...)` принимает
обученную в MAP-точке `nn.Sequential` с Linear, Tanh и ReLU без inplace.
Блоки GGN приближаются произведениями средних факторов; связи между слоями
отбрасываются. Это не полный Hessian. Пример: `examples/bayesian_mlp.py`.

## 7. Posterior sampling для WAIC/WBIC

Если перемешивать данные заново на каждом шаге, в первом столбце матрицы
WAIC окажутся разные наблюдения. Дисперсия тогда отразит и разницу между
объектами, и неопределённость весов. Поэтому алгоритм один раз сохраняет
батчи вместе с результатом случайных преобразований и использует их на
протяжении всей цепи. В памяти должна помещаться копия выборки.

Импорт: `from dl_complexity.integrations.torch import ...`.

```text
Langevin(step_size, num_draws, burn_in=0, thin=1,
         metropolis=False, minibatch=False, seed=None)
```

| Параметр | Значение |
| --- | --- |
| `step_size` | Положительный шаг цепи |
| `num_draws` | Число сохраняемых выборок |
| `burn_in=0` | Начальные пропускаемые шаги |
| `thin=1` | Число шагов между сохранёнными выборками |
| `metropolis=False` | `True` включает MALA с поправкой Метрополиса |
| `minibatch=False` | `True` включает SGLD с одним батчем на шаг |
| `seed=None` | Seed; при `None` выбирается случайный |

MALA требует full batch: `metropolis=True` и `minibatch=True` несовместимы.

```text
sample_posterior(context, *, data, sampler, prior_precision,
                 beta=1.0, localization=0.0)
prepare_posterior_log_likelihood(context, *, data, sampler, prior_precision)
prepare_tempered_likelihood(context, *, data, sampler, prior_precision)
```

`sampler` — объект `Langevin`. `beta` задаёт степень likelihood;
`localization` — дополнительную локализацию около исходных весов, меняющую target.
Первая функция возвращает `PosteriorDraws`, две следующие — входы WAIC и WBIC.
WAIC-preparer использует обычный posterior, WBIC-preparer — `beta=1/log(n)`.
Число шагов само по себе не доказывает сходимость или хорошее смешивание цепи.

## 8. Как учиться по ходу передачи меток: prequential coding

Импорт: `from dl_complexity.coding import ...`.
Исходники: `src/dl_complexity/coding/prequential/`.

Представим, что признаки известны и отправителю, и получателю, а передать
нужно метки. Обе стороны начинают с одной модели и одинаково обновляют её
по уже известным ответам. Если до раскрытия метки модель присвоила ей
вероятность $p$, идеальная длина её описания равна $-\log_2 p$ бит.
На метку с вероятностью $1/2$ уходит один бит, с вероятностью $1/8$ — три.

Сначала фиксируют прогноз, затем раскрывают метку и только потом обновляют
модель. Функции `prepare_*` выполняют обучение и записывают журнал прогнозов
в виде суммарных потерь по блокам. Оценщик проверяет и суммирует журнал.
Даже если две траектории обучения закончились одинаковыми весами, ранние
прогнозы могли различаться. Поэтому из конечных весов длину кода не восстановить.

| Функция | Протокол |
| --- | --- |
| `prepare_blockwise` | Новая модель на каждом прошлом префиксе |
| `prepare_online` | Одна модель, обновление на новом блоке после его оплаты |
| `prepare_replay` | Как online, но с повторением раскрытых примеров при обучении |

Общие параметры:

| Параметр | Смысл |
| --- | --- |
| `x` | Тензор `[N, ...]` с фиксированным порядком объектов |
| `y` | Метки `torch.long`, форма `[N]` |
| `n_classes` | Объявленное число классов, не меньше двух |
| `model_factory()` | Создать новое состояние модели, при необходимости с optimizer |
| `predict_logits=None` | Callback `(state, batch) → logits [B, C]`; без него состояние должно быть callable |
| `initial_code=None` | Суммарная стоимость начала **в натах**; по умолчанию равномерный код |
| `provenance=None` | Идентификаторы опыта |

### Blockwise

```text
prepare_blockwise(x, y, *, boundaries, model_factory, train, n_classes,
    predict_logits=None, initial_code=None,
    calibrator_factory=None, provenance=None)
```

- `boundaries`: возрастающие правые границы, например `[16,32,64,128,192]`.
  Первая задаёт равномерное начало, последняя должна равняться `N`.
- `train(state, prefix_x, prefix_y)`: обучить новую модель на прошлом префиксе.
- `calibrator_factory=None`: фабрика нового калибратора для каждого префикса.

### Online

```text
prepare_online(x, y, *, model_factory, update, n_classes, batch_size=1,
    predict_logits=None, initial_count=0, initial_code=None,
    calibrator=None, provenance=None)
```

- `update(state, new_x, new_y)`: обновить модель после оплаты нового блока.
- `batch_size=1`: размер нового кодируемого блока, не всей истории обучения.
- `initial_count=0`: число равномерно оплаченных начальных меток.
- `calibrator=None`: один калибратор на запуск, обновляемый после оплаты блока.

### Replay

```text
prepare_replay(x, y, *, model_factory, update, n_classes, replay_size,
    batch_size=1, predict_logits=None, initial_count=0, initial_code=None,
    calibrator=None, replay_policy=None, seed=0, provenance=None)
```

- `update(state, new_x, new_y, replay_x, replay_y)`: обучение с повторением примеров.
- `replay_size`: сколько раскрытых объектов выбирать; `0` отключает повторение.
- `replay_policy=None`: по умолчанию равномерная выборка без возвращения из
  раскрытого префикса; свой callback `replay_policy(stop)` возвращает индексы `< stop`.
- `seed=0`: seed выбора replay, а не инициализации модели или optimizer.

Replay выбирается после оплаты блока, поэтому может включать только что раскрытые
метки. Их стоимость второй раз не добавляется. Реализация использует доступ ко
всему префиксу, а не ограниченный reservoir buffer.

Callbacks могут менять состояние на месте и вернуть `None` либо вернуть новое
состояние. Они обязаны соблюдать причинность и не читать будущие метки из замыканий.

### Оценщики и журнал

`BlockwisePrequential(unit="nats")`, `OnlinePrequential(unit="nats")`,
`ReplayPrequential(unit="nats")` принимают соответствующий `PrequentialLedger`.
`unit` принимает `"nats"` или `"bits"`.

Журнал содержит `initial_nll`, `initial_count`, `entries`, `n`, `protocol`,
`provenance`. Запись `PrequentialEntry` хранит `start`, `stop`, `nll`,
`trained_until`, `calibrated_until=0`, `replay_indices=()`.
Границы — исключающие правые концы; NLL в журнале — суммарная, в натах.

Результат содержит `total`, `initial`, `predictive`, `per_observation`.

### Сколько бит займут четыре метки

Возьмём два класса и начнём со счётчиков $(1,1)$. Добавленная единица
не позволит обнулить вероятность ещё не встречавшегося класса. Функция
`predict` возвращает логарифмы счётчиков: после применения softmax получаются
счётчики, поделённые на их сумму. Значения `x` здесь задают порядок, сам
предиктор опирается только на частоты ответов.

```python
import math
import torch
from dl_complexity.coding import OnlinePrequential, prepare_online

x = torch.arange(4, dtype=torch.float64)[:, None]
y = torch.tensor([0, 1, 1, 0])

def predict(counts, batch):
    return counts.log().expand(len(batch), -1)

def update(counts, batch, labels):
    counts.add_(torch.bincount(labels, minlength=2))

ledger = prepare_online(
    x, y, model_factory=lambda: torch.ones(2, dtype=torch.float64),
    update=update, predict_logits=predict, n_classes=2,
)
result = OnlinePrequential(unit="bits").estimate(inputs=ledger)
assert math.isclose(result.primary.value.item(), math.log2(30), abs_tol=1e-12)
print(result.primary.value.item())  # 4.906890595608519
```

Восстановим прогнозы по шагам. Счётчики в таблице приведены **до** того,
как очередная метка повлияла на модель.

| Шаг | Счётчики классов 0 и 1 | Метка | Её вероятность | Цена, бит |
| ---: | --- | ---: | ---: | ---: |
| 1 | (1, 1) | 0 | $1/2$ | 1,000 |
| 2 | (2, 1) | 1 | $1/3$ | 1,585 |
| 3 | (2, 2) | 1 | $1/2$ | 1,000 |
| 4 | (2, 3) | 0 | $2/5$ | 1,322 |

Вероятность последовательности равна произведению условных вероятностей,
то есть $1/30$. После логарифмирования получаем $\log_2 30\approx4{,}907$ бит.
Равномерный прогноз обошёлся бы в 4 бита. На этой последовательности адаптация
оказалась дороже на 0,907 бита: на втором и четвёртом шагах модель давала
верной метке меньше половины вероятности. Дробное число здесь означает
идеальную длину кода, а не размер записанного файла.

В [главе о последовательном кодировании](prequential.md) вместо счётчиков
используется нейронная сеть. Правило о моменте раскрытия метки остаётся тем же.

## 9. Температурная калибровка

На втором шаге модель выбрала бы класс 0, хотя наблюдался класс 1.
Можно ли сократить длину описания, не меняя выбранный класс? Если разделить
логиты на температуру $T>1$, распределение станет ближе к равномерному.
Например, при $T=2$ вероятность класса 1 вырастет с $1/3$ до
$1/(1+\sqrt{2})\approx0{,}414$. Класс 0 останется наиболее вероятным,
но неверный прогноз обойдётся дешевле. На уверенном верном прогнозе та же
операция увеличила бы стоимость.

`TemperatureScaler(temperature=1.0, steps=30, learning_rate=0.05)`:

| Параметр / метод | Значение |
| --- | --- |
| `temperature=1.0` | Положительная начальная температура T |
| `steps=30` | Число шагов Adam при каждом обновлении T |
| `learning_rate=0.05` | Шаг обучения температуры |
| `log_probs(logits)` | Рассчитать `log_softmax(logits / T)` |
| `update(logits, targets)` | Подогнать T по раскрытым меткам; `fit` — алиас |

Калибровка меняет уверенность, сохраняет argmax для фиксированных logits и
не обучает веса сети. Улучшение будущей NLL не гарантировано.
Для каждого независимого запуска нужен новый экземпляр калибратора.

## 10. Двухчастный MDL

Последовательный код требует, чтобы получатель воспроизвёл обучение.
Можно договориться иначе: сначала отправить уже обученную модель, затем
закодировать ответы по её прогнозам. Если бинарное описание модели заняло
$B$ бит и после декодирования получились веса $\tilde\theta$, полная длина
для дискретных ответов равна

$$
L=B+\frac{\mathrm{NLL}(D\mid\tilde\theta)}{\log 2}\quad\text{бит}.
$$

Допустим, квантование сэкономило 100 бит, а суммарная NLL выросла на 80 нат.
На передачу ответов уйдёт дополнительно $80/\log 2\approx115{,}4$ бита.
Всё сообщение стало на 15,4 бита длиннее. Если бы мы измерили NLL исходной
сети, то вовсе не заметили бы этой потери.

Импорт: `from dl_complexity.coding import TwoPartMDL, prepare_two_part`.

```text
prepare_two_part(context, *, data, codec, model_factory=None,
    data_code_convention="discrete", resolution_adjustment_nats=0.0)
TwoPartMDL(unit="nats")
```

Функция кодирует и декодирует модель, затем оценивает likelihood **декодированной**
модели. `codec` задаёт бинарное описание; `model_factory` — необязательную фабрику
согласованной архитектуры. `unit` — `"nats"` или `"bits"`.

`data_code_convention="discrete"` применяется к дискретным меткам.
Для непрерывных плотностей нужно явно задать `"quantized"` и
`resolution_adjustment_nats` — поправку за разрешение. Плотность сама по себе
не является вероятностью отдельного наблюдаемого числа.

Можно передать готовый `TwoPartInputs(model_bits, data_nll, n, ...)`.
`model_bits` измеряется в битах, `data_nll` — в натах независимо от единиц выхода.
Результат содержит `total`, `model`, `data`, `per_observation`.

## 11. Сжатие и бинарный кодек

Уменьшить число ненулевых весов и сократить сообщение — разные задачи.
Если после обнуления половины весов записать всю матрицу в плотном формате,
нули займут столько же места, сколько прежние значения. В разреженном формате
придётся передавать позиции ненулевых элементов. Выгоден ли такой обмен,
покажет длина получившегося сообщения.

Импорт: `from dl_complexity.compression import ...`.

| Объект / функция | Параметры | Действие |
| --- | --- | --- |
| `MagnitudePruning` | `fraction=0.5`, от 0 до 1 | Обнулить малые matrix/kernel-веса; biases не затрагиваются |
| `LowRankApproximation` | `rank`, неотрицательное целое | Усечь SVD двумерных матриц весов |
| `UniformQuantization` | `bits=8`, от 1 до 16 | Округлить параметры на равномерную сетку |
| `uniform_quantize` | `tensor`, `bits=8` | Вернуть индексы уровней и метаданные; `.dequantize()` восстанавливает значения |
| `BinaryModelCodec` | `encoding="dense"`, `transform=None`, `bits=8`, `rank=1` | Создать бинарное сообщение модели |

Преобразования вызываются как `transform.apply(model)` и возвращают копию.
Доступные `encoding`: `"dense"`, `"sparse"`, `"low_rank"`, `"quantized"`.
`transform` позволяет применить преобразование перед кодированием.
`bits` используется для quantized, `rank` — для low-rank.

`codec.encode(model)` возвращает `EncodedModel` с `payload` и `length_bits`.
`codec.decode(encoded, model_factory=None)` восстанавливает модель.
Длина учитывает заголовок, архитектуру и метаданные. Одно лишь обнуление или
округление весов не гарантирует уменьшения размера сообщения.

## 12. Проекция Arora и граница риска

У короткого описания есть ещё одно применение. Если мы заранее договорились
о $q$ коэффициентах с $r$ вариантами каждого, то возможных моделей не больше
$r^q$. Это позволяет одновременно ограничить ошибку обобщения для всего
конечного семейства. Важно, чтобы способ интерпретации коэффициентов
не подбирался по тем же данным в обход подсчёта вариантов.

Проекция из `dl_complexity.compression`:

| Функция / класс | Параметры |
| --- | --- |
| `make_projection_helpers` | `model`, `n_projections`, обязательный `seed` |
| `matrix_project` | `matrix`, `helper`, `coefficient_alphabet` |
| `AroraMatrixProject` | `helpers`: словарь по именам параметров; `coefficient_alphabet`: конечная сетка |
| `nominal_projection_count` | `epsilon`, `eta`: настройки номинального числа проекций |

`AroraMatrixProject(...).project(model)` возвращает сжатое представление.
Helper-направления и алфавит должны быть согласованы с условиями конечного семейства.

Импорт границы: `from dl_complexity.bounds import ...`.

- `AroraCompressionBound(delta=0.05)` — `delta` задаёт вероятность нарушения границы.
- `prepare_arora_projection(original, projected, data, ...)` — сертификат для проекции.
- `prepare_arora_compression(original, compressed, data, ...)` — сертификат для
  явно заданной пары моделей и конечной параметризации.
- `arora_inputs_from_logits(original_logits, compressed_logits, targets, ...)` —
  подготовка из уже вычисленных logits всей выборки.

Обязательные настройки подготовки: `margin`, `helper_is_data_independent`,
`alphabet_is_data_independent`. В двух последних функциях дополнительно нужны
`parameter_count=q` и `values_per_parameter=r`; для проекции они берутся из её
конечного представления. Идентификатор `compressed_state_id=None` необязателен;
функция из logits также принимает `provenance=None`.

Вход `AroraCompressionInputs` хранит margin loss, размер выборки, `q`, `r`,
`margin`, максимальное искажение logits, декларации независимости и метаданные.
Сертификат должен охватывать всю обучающую выборку, искажение — не превышать
`margin/2`. Декларации независимости сами по себе её не доказывают.
Возвращается условная граница риска **сжатой** модели в `probability`.
В библиотеке реализован вариант теоремы 2.1 с явным уровнем доверия,
а не теорема 4.1.

**Почему в проверке стоит половина отступа?** Отступ — разность между
логитом верного класса и наибольшим из остальных. При сжатии первый может
уменьшиться на $\varepsilon$, второй — вырасти на $\varepsilon$.
Тогда разность уменьшится на $2\varepsilon$. Если исходный отступ больше
порога $\gamma$, а $\varepsilon\leq\gamma/2$, знак разности останется
положительным.

Пусть $\widehat L_\gamma$ — доля обучающих объектов с исходным отступом
не больше $\gamma$. При независимых одинаково распределённых наблюдениях
и выполнении условий сертификата с вероятностью не менее $1-\delta$
по выбору обучающей выборки риск ошибки сжатой модели удовлетворяет

$$
R_{\mathrm{compressed}}\leq \widehat L_\gamma+
\sqrt{\frac{q\log r+\log(1/\delta)}{2n}}.
$$

Если правая часть больше единицы, граница не даёт информации сверх того,
что вероятность ошибки не превышает 1. Это не означает, что классификатор
ошибается на всех объектах.

## 13. Диагностики и явное обучение

Как выяснить, почему сжатая модель не дала выигрыша? Начните с весов.
Если доля нулей выросла, а длина сообщения нет, проверьте формат кодирования.
Если сообщение стало короче, но выросла полная длина MDL, сравните NLL
исходной и восстановленной сетей на одних и тех же примерах. Для этих
проверок достаточно уже полученных весов. Повторное обучение изменило бы
сразу две вещи: сами веса и способ их представления.

`WeightStatistics(trainable_only=False, spectral=False)` из
`dl_complexity.diagnostics` возвращает число параметров, L1/L2, долю нулей
и нормы отдельных тензоров. `trainable_only=True` ограничивает выборку обучаемыми
параметрами; `spectral=True` добавляет спектральные нормы двумерных матриц.
Вместо контекста можно передать `WeightInputs(weights, provenance=None)`.
Единого `primary` у диагностик нет.

`run_training(context, seed=...)` из `dl_complexity.integrations.torch` явно
запускает `context.training`: вызывает `train(model, **config)` с заданным внешним
seed, возвращает `TrainingRun` и записывает метаданные в `context.runs`.
Создание `TrainingRecipe` или вызов оценщика не запускают это обучение автоматически.

## 14. Где искать реализацию

| Папка / файл | Что находится |
| --- | --- |
| `src/dl_complexity/base.py`, `context.py`, `data.py`, `results.py` | Общий интерфейс и объекты |
| `src/dl_complexity/evaluation.py` | `ComplexitySuite` |
| `src/dl_complexity/criteria/` | AIC/BIC/HQIC/WAIC |
| `src/dl_complexity/bayesian/` | WBIC, variational, Laplace/KFAC |
| `src/dl_complexity/coding/prequential/` | Blockwise/online/replay и калибровка |
| `src/dl_complexity/coding/two_part.py` | Двухчастный MDL |
| `src/dl_complexity/compression/` | Преобразования, кодек и проекция Arora |
| `src/dl_complexity/bounds/` | Сертификаты и граница риска |
| `src/dl_complexity/diagnostics/` | Статистики весов |
| `src/dl_complexity/integrations/torch/` | Likelihood, sampling и обучение |

Для самостоятельной проверки вернитесь к двум режимам измерений.
Что изменится, если известное стандартное отклонение равно 3 вместо 1?
Обе оценки средних останутся прежними, но выигрыш в удвоенной NLL станет
равен $9/3^2=1$. Этого уже недостаточно, чтобы покрыть штраф $\log 4$
за второй параметр. Чтобы сверить вывод в коде, поменяйте `sigma` у первой
модели и пересчитайте логарифм правдоподобия второй с той же дисперсией,
включая нормировочную константу. Сравнение моделей имеет смысл только
тогда, когда обе описывают одни измерения при согласованных условиях.
