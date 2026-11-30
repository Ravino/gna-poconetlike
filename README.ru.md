[English](README.md) | **Русский**

# gna-poconetlike: шумоподавление микрофона в реальном времени для PipeWire на Gaussian & Neural Accelerator

Фильтр микрофона для Linux, который убирает шум из голоса в реальном времени. Нейросеть
[`noise-suppression-poconetlike-0001`](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/intel/noise-suppression-poconetlike-0001)
(Intel, Open Model Zoo, Apache-2.0) работает на ускорителе Intel Gaussian & Neural Accelerator (GNA 3.5) через открытые
драйвер и библиотеку из [gna](https://github.com/Ravino/gna). 55 из 56 свёрток сети считаются на ускорителе, остальное на CPU.
Результат появляется как обычный микрофон PipeWire.

Проверено на Debian 13, Linux `7.3.4+deb13-amd64`, Intel Arrow Lake (GNA 3.5). На других конфигурациях не проверялось.
Происхождение и лицензия модели описаны в `NOTICE`.

## Как это работает

`nsfilter` - один процесс на микрофон. Capture-поток читает узел микрофона, playback-поток публикует результат как обычный
`Audio/Source`. Частота графа 48 кГц понижается до 16 кГц модели, кадры по 2048 отсчётов (128 мс) считаются в рабочем потоке
(сегменты на CPU и на GNA), затем сигнал возвращается к 48 кГц. Realtime-колбэки только передискретизируют и передают отсчёты
через lock-free кольца. Если виртуальный микрофон 1.5 с никто не читает, расчёт останавливается: GNA и CPU заняты только для
микрофонов, которые используются.

Задержка около 390 мс: запас 320 мс (покрывает кадр 128 мс и около 60 мс расчёта), 40 мс задержка модели и 24 мс подавление
реверберации. `--latency-ms` меняет запас.

Замеры на Arrow Lake: кадр считается около 66 мс (CPU 15 мс, GNA 51 мс) при бюджете 128 мс; выход совпадает с float-моделью с
SNR 53-61 дБ. Все измерения в `docs/`.

## Состав

- `src/` - C++: `nsfilter` (фильтр PipeWire), `nspipe` (офлайн-конвейер), `gnahost` (C API над Gna2 для Python) и пробы
- `py/` - выгрузка слоёв, квантование, точность, мощность и гибридный запуск CPU/GNA
- `patches/` - исправление activation-segments для CNN2D в libgna
- `scripts/` - загрузка модели и речи, установщик, генератор цепочек, журнал здоровья, синхронизация громкости
- `pipewire/`, `systemd/` - пресеты filter-chain и шаблоны пользовательских служб
- `docs/` - измерения
- `build/`, `data/`, `work/` - не под git (результаты сборки, данные модели и речи, рабочая папка)

## Сборка

Нужны открытая libgna из [gna](https://github.com/Ravino/gna) (рядом с репозиторием или через `GNA35=`), OpenVINO (библиотеки
даёт Python-пакет `openvino`), `libpipewire-0.3-dev`, `libspa-0.2-dev` и компилятор C++17.

```
make                                  # build/libgnahost.so + пробы
scripts/fetch_model.sh                # data/model/m.xml, m.bin  (PROXY=socks5h://host:port при необходимости)
python3 scripts/fetch_speech.py       # data/speech/s_*.f32      (нужен ffmpeg)
scripts/build_libgna_act.sh           # build/libgna-act (libgna + патч activation-segments)
ln -sf ../data/model/m.xml work/m.xml; ln -sf ../data/model/m.bin work/m.bin; ln -sf ../build/gna_conv_act work/gna_conv_act
```

Конвертация модели в GNA-bundle (из `work/`, Python с OpenVINO):

```
python ../py/export_bundle.py ../build/bundle ../data/speech/s_5895.f32,../data/speech/s_5694.f32,../data/speech/s_3000.f32
```

Готовый bundle (`gna.bin` и 56 пар сегментов) также приложен к релизам репозитория.

Сборка фильтра PipeWire (`OV` - каталог `openvino` вашего Python-окружения):

```
g++ -O3 -march=native -std=c++17 src/nsfilter.cpp -I$OV/include -I/usr/local/include/gna $(pkg-config --cflags libpipewire-0.3) \
    -L$OV/libs -l:libopenvino.so.2641 -L/usr/local/lib -lgna $(pkg-config --libs libpipewire-0.3) -lpthread \
    -Wl,-rpath,$OV/libs -Wl,-rpath,/usr/local/lib -o build/nsfilter
```

Офлайн-запуск без PipeWire: `build/nsfilter --bundle build/bundle --file in48.f32 out48.f32`. Чистый тон модель подавляет как не-речь,
проверяйте на речи. Офлайн-конвейер: соберите `nspipe` той же командой, но с `src/nspipe.cpp` и без флагов PipeWire
(`-o build/nspipe`), затем `build/nspipe hybrid build/bundle in.f32 out.f32`.

## Установка как пользовательской службы

```
scripts/install.sh      # рендерит юниты systemd, цепочки PipeWire и env-файлы (@NSPORT@, @HOME@, @SCARLETT_SERIAL@)
systemctl --user daemon-reload && systemctl --user restart pipewire
systemctl --user enable --now gna-mic@scarlett gna-mic@headset gna-mic@laptop speech-volume-sync nsport-health.timer
```

- `systemd/gna-mic@.service` - шаблон: экземпляр `NAME` читает `~/.config/nsport/NAME.env` с переменными `CAPTURE`
  (узел микрофона), `SOURCE` (имя виртуального микрофона), `DESC` и `OPTS`. Экземпляры: `scarlett`, `headset`, `laptop`
  (микрофоны `gna_mic_scarlett`, `gna_mic_headset`, `gna_mic_laptop`).
- `install.sh` сам определяет серийный номер Focusrite (`SCARLETT_SERIAL=...` задаёт вручную). Для других микрофонов правьте `CAPTURE`.
- Студийные цепочки видны как «Scarlett/Headset/Laptop - Studio (GNA)», простые GNA-микрофоны как «... - Denoise only (GNA)».
  Источник по умолчанию в системе не меняется.
- После каждого `systemctl --user restart pipewire` перезапускайте и `gna-mic@*`.
- Чтобы слушать цепочку в наушниках: `pw-link scarlett_in1_studio:capture_MONO <узел вывода>:playback_FL` (и `_FR`).
- Отключить: `systemctl --user disable --now gna-mic@headset gna-mic@laptop gna-mic@scarlett`.
- Пробная установка в отдельную папку: `DEST_SYSTEMD=/tmp/x/sd DEST_PW=/tmp/x/pw DEST_ENV=/tmp/x/env scripts/install.sh`.

## Параметры

`nsfilter --bundle DIR --capture NODE --source NAME [--description TEXT] [--rate 48000] [--threads N] [--latency-ms 320]` плюс
этапы обработки ниже (все проверены на реальных записях и выбраны на слух):

- Восстановление. Модель работает на 16 кГц, поэтому в её выходе нет ничего выше 8 кГц и около 6-8 дБ меньше низа, чем у цепочек
  на RNNoise. `--air-db G` возвращает полосу выше 8 кГц из выровненного по времени входа (с гейтом по очищенному сигналу),
  `--low-shelf-db G` добавляет низкую полку на 250 Гц. При `--air-db -2 --low-shelf-db 6` спектр остаётся в пределах 5 дБ от
  необработанного.
- Подавление реверберации комнаты `--dereverb RT60 --dereverb-over X`: спектральное вычитание позднего хвоста по экспоненциальной
  модели затухания (STFT 512 на 16 кГц). На речи с синтетическим откликом (RT60 0.5 с) даёт 0.6-0.9 дБ SI-SDR, на слух эффект хороший.
- Приоритет RT `--rt 10` просит у RTKit (DBus, без правки limits.d) nice -15 для процесса и SCHED_FIFO 10 для рабочего потока;
  под нагрузкой 24 циклов провалы снизились с 566 до 17 за 25 с. Оставьте `--latency-ms 320`: при 250 выровненная полоса выше 8 кГц
  вырезается гейтом.
- Подавитель щелчков клавиатуры `--declick DB` и входной выравниватель `--pre-agc TARGET_DB` реализованы и проверены, но в итоговом
  пресете выключены (слова получались рваными). `--agc` и `--dry-db N` выключены по умолчанию и не используются.

## Студийные пресеты

`pipewire/70-scarlett-input1-studio.conf`, `71-studio-headset.conf` и `72-studio-laptop.conf` вместе с `systemd/env/*.env` -
пресеты, которые используются каждый день. Цепочка Scarlett: ФВЧ 80 Гц, узел RNNoise (обход), гейт, тёплая полка 150 Гц +5.5 дБ,
пик 105 Гц +5.5 дБ, срез «мути» -4.5 дБ на 350 Гц, присутствие +2.5 дБ на 4 кГц, де-эссер -1.5 дБ на 6.8 кГц, ламповое искажение,
экспандер, выравниватель, компрессор, полка воздуха 10 кГц +3.5 дБ, лимитер; `--rt 10` на всех микрофонах. Цепочки гарнитуры и
ноутбука генерируются из неё скриптом `scripts/gen_studio_chains.sh` (у гарнитуры дополнительно бас, присутствие и параллельный
компрессор). Пробовали и отвергли (без измеримой пользы): гармонический эксайтер, компрессор баса, сильный выравниватель,
гейт по сайдчейну, мультиполосный.

## Журнал здоровья

`nsport-health.timer` каждые 30 минут добавляет строку в `~/.local/state/nsport-health.log`: состояние служб, провалы, нагрузка,
приоритет RT и память процессов.

## Ограничения

- Модель пропускает резкие громкие импульсы (хлопки, сильные удары) и убирает непрерывный шум. Тихие щелчки убираются.
- Выше 8 кГц звук восстанавливается из входа, а не генерируется моделью.
- Проверено только на Scarlett 2i2, гарнитуре Logitech и микрофоне ноутбука.
