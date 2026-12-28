# 모던 그란데(`grande`)를 고치는 법

1. **다시 만든다**: 저장소의 맨 위 폴더에서
   `uv run --no-project --python 3.13 --with bpy==5.3.1 --with scipy --with shapely python cars/modern/grande/make/make.py`
   모양만 빨리 보려면 뒤에 `shade=0`. 스크립트에서 처음부터 다시 만들려면 `fresh`(손으로 고친 것이 사라진다).
2. **손으로 고친다**: Blender에서 `cars/modern/grande/make/parts.glb`를 열어 고치고 같은 자리에 쓴 다음 1을 한다. 부품과 재질의 이름은 `cars/exodus/x80/make/notes.md`와 같다.
3. `npm run check -- cars/modern/grande`, `npm run look -- cars/modern/grande`.

## 무엇이 어디에

| 파일 | 무엇 |
|---|---|
| `shape.py` | 겉면이 지나는 점. 앞 범퍼 `NOSE`, 뒤 `TAIL`, 옆 `SIDE`, 어깨 `CREASE` |
| `panels.py` | 판의 윤곽, 그릴의 그물 `net`, 앞등 `LENS` `INNER`, 뒷등, 범퍼 |
| `rims.py` | 번개 모양 살 열여덟의 휠(`BAR` 하나를 돌려 놓는다) |
| `parts.py` | 거울, 와이퍼, 안테나, 바닥, 실내 |

## 어떻게 쟀나

사진 일곱 장의 카메라를 함께 풀었다: 초점거리는 사진의 EXIF, 크기는 제원표(전장, 전폭, 전고, 축간거리). 남은 어긋남의 가운데 값은 2000픽셀 사진에서 1.5~2.9픽셀이다. 윤곽은 사진에서 찍은 점을 그 카메라로 겉면에 얹은 것이다.

## 아직 거친 것

실내(다온의 것을 자리만 맞췄다), 뒷등의 속, 뒤 어깨가 뒷등과 만나는 곳. 엔진 소리는 `about.json`의 `driving.motor`에서 `npm run engine -- cars/modern/grande`이 만든다. 관의 길이는 어림이다.
