# 엑소더스 X80(처음 이름은 다온)을 손으로 고치는 법

1. **연다**: Blender에서 File → Import → glTF 2.0로 `cars/exodus/x80/make/parts.glb`를 연다. 부품이 이름으로 나뉘어 있다.
2. **고치고 같은 자리에 쓴다**: File → Export → glTF 2.0, 형식 glTF Binary(.glb), 같은 이름 `parts.glb`. 다른 설정은 그대로 둔다.
3. **차로 만든다**: 저장소의 맨 위 폴더에서
   `uv run --no-project --python 3.13 --with bpy==5.3.1 --with scipy --with shapely python cars/exodus/x80/make/make.py`
   모양만 빨리 보려면 뒤에 `shade=0`을 붙인다(빛이 닿는 정도를 굽지 않는다). 보내기 전에는 붙이지 않고 다시 한다. 그다음 `npm run sounds -- cars/exodus/x80`, `npm run check -- cars/exodus/x80`, `npm run look -- cars/exodus/x80`.

`x80.glb`와 `x80.json`이 모든 단계까지 새로 써진다. 고친 부품의 이름이 `changed by hand:` 뒤에 나온다. 아무것도 고치지 않았으면 `nothing`이고 차는 전과 같다.

## 부품의 이름

| 이름 | 무엇 |
|---|---|
| `hood` `fender` `door_front` `door_rear` `side` `boot_lid` `roof` | 차체의 판 |
| `bumper_front` `grille` | 앞 범퍼의 칠한 면과 밑단, 그릴과 아래 흡기구의 테와 그물과 가로 살 |
| `bumper_rear` | 뒤 범퍼와 배기구, 반사기 |
| `headlamp` `taillamp` `taillamp_lid` | 앞등, 뒷등의 옆판 쪽과 트렁크 쪽 |
| `windscreen` `rear_window` | 앞유리와 뒷유리. 옆 유리는 문에 붙어 있다 |
| `mirror` `wipers` `fin` `plate_front` `plate_rear` `cowl` `underneath` | 거울, 와이퍼, 안테나, 빈 번호판, 와이퍼 밑, 바닥 |
| `cabin` `steering` | 실내, 운전대 |
| `wheel_front` `wheel_rear` | 앞바퀴와 뒷바퀴. 한쪽만 있고 나머지는 만들 때 놓는다 |

- 왼쪽과 오른쪽이 같은 부품은 왼쪽 것만 고친다. `_mirrored`가 붙은 것은 같은 그물을 뒤집어 놓은 것이라 함께 바뀐다. 한쪽만 다르게 하려면 그 물체에서 Object → Relations → Make Single User → Object & Data.
- 가운데에 하나만 있는 것은 이름 뒤에 `_middle`이 붙기도 한다.
- 새 물체를 더하려면 이름을 위의 이름으로 시작한다. 예: `grille_bar`. 그 부품과 함께 움직이고 함께 단계가 만들어진다.

## 재질의 이름이 역할이다

재질의 색은 게임이 정하고 이름만 쓴다. 자주 쓰는 것:

| 이름 | 무엇 |
|---|---|
| `paint` | 칠 |
| `gloss` `trim` | 반짝이는 검정, 무광 검정 |
| `chrome` `silver` `steel` | 크롬, 은색, 어두운 쇠 |
| `glass` | 유리 |
| `day` `low` `high` `turn` | 주간등, 하향등, 상향등, 지시등 |
| `band` `marker` `reverse` | 미등과 제동등, 뒤의 붉은 덮개, 후진등 |
| `dark` `void` | 등의 속 바탕, 뚫린 곳의 안쪽 |
| `alloy` `spoke` `tyre` | 휠의 깎인 면, 휠의 어두운 면, 타이어 |

등의 빛은 그 재질의 면에서 나온다. 등을 옮기면 빛도 따라온다.

## 멀리 보이는 단계

먼 단계는 손대지 않아도 된다. `make.py`가 이렇게 만든다.

| 무엇을 했나 | 먼 단계 |
|---|---|
| 점을 옮기거나 물체를 옮기고 키움 | 스크립트가 오려 둔 먼 단계가 같은 만큼 따라 움직인다 |
| 삼각형을 더하거나 지움 | 고친 물체를 스스로 줄여서 만든다 |
| 새 물체를 더함 | 그 물체를 3분의 1, 12분의 1로 줄여서 만든다. `changed by hand:` 뒤에 `grille +`처럼 나온다 |

그물(`grille`)과 휠은 되도록 점만 옮긴다. 삼각형을 더하거나 지우면 줄일 때 살이 끊긴다. 판의 가장자리를 옮길 때는 이웃한 판의 가장자리도 함께 옮겨야 틈이 벌어지지 않는다. 차체 전체의 모양은 아래의 스크립트로 바꾸는 편이 낫다.

삼각형의 한도는 단계마다 26,000, 7,000, 2,000, 200이고 지금 25,092, 6,756, 1,818, 98이다. 바퀴는 네 번 세니 앞뒤 바퀴에 하나를 더하면 차에는 둘씩 더해진다. `x80.glb`의 크기도 한도 1.5 MB에 거의 찼다. 크게 더하려면 먼저 덜어 낸다: 그릴과 흡기구의 그물이 가장 많이 쓴다.

## 스크립트로 고치기

| 파일 | 무엇 |
|---|---|
| `shape.py` | 겉면. 옆에서 본 가운데 선, 어깨, 벨트, 지붕 옆 선, 앞과 뒤의 단면 |
| `panels.py` | 겉면에서 오리는 윤곽: 보닛, 문, 창, 그릴, 등, 범퍼, 배기구 |
| `parts.py` | 거울, 손잡이, 와이퍼, 번호판, 실내, 좌석 |
| `rims.py` | 휠과 타이어 |
| `sound.py` | 엔진 소리. 녹음이 아니라 폭발 순서에서 계산한 것 |
| `make.py` | 모두 합쳐 쓴다. `parts.glb`에서 손으로 고친 것을 넣는다. 뒤에 `fresh`를 붙이면 스크립트만으로 짓는다 |

- 스크립트를 고친 뒤에는 `make.py fresh`로 돌린다. `parts.glb`를 스크립트대로 새로 쓰므로 **손으로 고친 것은 사라진다.** 손으로 고친 뒤에는 붙이지 않는다.
