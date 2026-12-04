# Реестр источников ЛР14

| Файл | Происхождение | Правовой статус |
| --- | --- | --- |
| `content_c2.png` | Собственная генерация в Engee 03.12.2026. Stability AI SD Turbo, бриф 2 ЛР5, seed 101. [Закреплённая ревизия модели](https://huggingface.co/stabilityai/sd-turbo/tree/b261bac6fd2cf515557d5d0707481eafa0485ec2) | Учебное использование модели по [Stability AI Community License](https://huggingface.co/stabilityai/sd-turbo/blob/b261bac6fd2cf515557d5d0707481eafa0485ec2/LICENSE.md). |
| `style_kandinsky.jpg` | Василий Кандинский, «Композиция VII», 1913, холст, масло, Государственная Третьяковская галерея. Репродукция с [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Vassily_Kandinsky,_1913_-_Composition_7.jpg), копия шириной 960 px. | Commons указывает PD-Art и Public Domain Mark 1.0. Статус проверен 03.12.2026 на странице файла. |

Бриф 2: «square podcast cover about the city environment, abstract layered skyline of geometric shapes, teal and orange palette, minimal flat style, no text, no people». Один шаг, guidance scale 0, 512 × 512, CPU float32, seed 101, три потока и один межоперационный поток. Хэши входных файлов и адрес копии картины записаны в [паспорте подготовки](../artifacts/inputs/sources.json).

Экстрактор VGG19 из учебной библиотеки использует замороженные веса TorchVision IMAGENET1K_V1. [Файл весов](https://download.pytorch.org/models/vgg19-dcbb9e9d.pth) · [Gatys, Ecker, Bethge, 2015](https://arxiv.org/abs/1508.06576).
