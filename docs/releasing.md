---
orphan: true
---

# Как выпустить DL Complexity в PyPI

## Один раз доверить публикацию GitHub Actions

1. В репозитории `intsystems/dl-complexity` откройте **Settings → Environments**
   и создайте окружение `pypi`. Назначьте независимого проверяющего в **Required
   reviewers**, включите **Prevent self-review** и разрешите развёртывание
   только с тегов `v*` через **Selected branches and tags** (тип правила **Tag**).
   Не добавляйте правила для веток. См. [настройку окружений GitHub](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments).
2. В [PyPI → Publishing](https://pypi.org/manage/account/publishing/)
   проверьте настройки ожидающего издателя (pending publisher):

   | Поле | Значение |
   | --- | --- |
   | PyPI project name | `dl-complexity` |
   | Owner | `intsystems` |
   | Repository | `dl-complexity` |
   | Workflow | `publish.yml` |
   | Environment | `pypi` |

   Если сейчас окружение не указано, замените эту запись на запись с
   окружением `pypi`. Ожидающий издатель **не резервирует имя**: проект
   создаётся при первой успешной загрузке. См. [первый выпуск через Trusted Publishing](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
   API-токен не нужен: задание публикации авторизуется через OIDC.

## Выпустить версию

1. Убедитесь, что версия в `pyproject.toml` совпадает с версией в
   `CHANGELOG.md` и ещё не опубликована. Для первого релиза это `0.1.0`.
   Выберите конкретный коммит в `master`: изменения прошли ревью, а проверки
   тестов, документации и пакета завершились успешно именно на этом коммите.
2. Создайте GitHub Release с тегом `v0.1.0` на выбранном коммите. Добавьте
   примечания из changelog. Опубликуйте обычный релиз, не черновик и не
   pre-release. Публикация релиза запускает workflow **Package and publish**.
   PR и push в `master` проверяют сборку, но не загружают её на PyPI.
3. В Actions проверьте, что сборка и проверки прошли и артефакт
   `python-distributions-<номер попытки>` содержит один wheel и один архив исходников.
   Назначенный проверяющий одобряет развёртывание в `pypi` после проверки
   тега, коммита и артефакта. Задание **Publish to PyPI** загружает именно
   проверенные архивы из этого запуска.
4. Откройте [страницу проекта на PyPI](https://pypi.org/project/dl-complexity/):
   проверьте номер версии, README и наличие обоих файлов. Для `0.1.0`
   выполните из чистого виртуального окружения вне checkout:

   ```bash
   python -m pip install --index-url https://pypi.org/simple "dl-complexity==0.1.0"
   python -c "import dl_complexity; from importlib.metadata import version; assert version('dl-complexity') == '0.1.0'"
   ```

## Если загрузка завершилась ошибкой

Проверьте журнал Actions и список файлов версии на PyPI. Если не загружен
ни один файл, устраните причину и повторите задание с тем же проверенным
артефактом. Если загрузился только один файл, не включайте `skip-existing`
и не пытайтесь перезалить этот файл: опубликованный файл нельзя заменить.
Сверьте его SHA256 с проверенным артефактом. Если версия осталась неполной,
выпустите новую patch-версию через обычный процесс, не перемещая старый тег.
